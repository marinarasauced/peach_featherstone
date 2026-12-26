// =================================================================================================
// newton_peach.cu
//
// Date : 2026-12-26
// Created by : Marina NELSON
//
// This file implements the CUDA kernels for the Newton peach solver: model construction from
// per-world parameters, distance-field terrain setup, forward stepping, and reverse-mode adjoints.
//
// =================================================================================================

#include "newton_peach.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include <cuda_runtime_api.h>

#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/adjoint/model.cuh"


namespace newton_peach {

    namespace fs = peach::featherstone;
    namespace quad = peach::featherstone::quadruped;
    namespace math = peach::math;

    using PeachModel = quad::FullModel;

    static_assert(quad::LEGS == LEGS);

    namespace {

        constexpr int BLOCK_SIZE = 128;

        static_assert(sizeof(quad::BodySphere) == SPHERE_FLOATS * sizeof(float), "the sphere arrays hold BodySphere values");


        inline void cuda_check(cudaError_t err, const char* what)
        {
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
            }
        }


        fs::RigidBodyInertia6f body_from(const float* p)
        {
            const math::Symmetric3f inertia{p[4], p[5], p[6], p[7], p[8], p[9]};
            return fs::RigidBodyInertia6f::from_com(p[0], math::Vector3f{p[1], p[2], p[3]}, inertia);
        }


        struct TerrainView {
            fs::terrain::DistanceField field{};

            __device__ __forceinline__ fs::terrain::DistanceSample distance(math::Vector3f center) const { return field.distance(center); }
        };


        __device__ __forceinline__ bool is_state_finite(const quad::RobotState& s)
        {
            float x[quad::NX];
            s.to_array(x);
            bool ok = true;
            for (int i = 0; i < quad::NX; ++i) { ok = ok && isfinite(x[i]); }
            return ok;
        }


        __device__ __forceinline__ math::Vector3f load3(const float* p) { return {p[0], p[1], p[2]}; }


        __global__ void step_kernel(StepArrays io, TerrainView terrain, ContactConfig cs)
        {
            const int w = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            if (w >= io.world_count) { return; }

            const int fq = io.free_q_start[w];
            const int fd = io.free_qd_start[w];
            const int* lq = io.leg_q + 12 * w;
            const int* ld = io.leg_qd + 12 * w;
            const float* params = io.params + static_cast<std::size_t>(PARAMS) * w;

            const bool active = io.active == nullptr || io.active[w] != 0;
            if (!active) {
                for (int i = 0; i < 7; ++i) { io.joint_q_out[fq + i] = io.joint_q[fq + i]; }
                for (int i = 0; i < 6; ++i) { io.joint_qd_out[fd + i] = io.joint_qd[fd + i]; }
                for (int i = 0; i < 12; ++i) {
                    io.joint_q_out[lq[i]] = io.joint_q[lq[i]];
                    io.joint_qd_out[ld[i]] = io.joint_qd[ld[i]];
                }
                if (io.contact_f) {
                    float* f = io.contact_f + static_cast<std::size_t>(6) * SLOTS * w;
                    for (int k = 0; k < 6 * SLOTS; ++k) { f[k] = 0.0f; }
                }
                if (io.rigid_contact_normal) {
                    float* n = io.rigid_contact_normal + static_cast<std::size_t>(3) * SLOTS * w;
                    for (int k = 0; k < SLOTS; ++k) {
                        n[3 * k + 0] = 0.0f; n[3 * k + 1] = 0.0f; n[3 * k + 2] = 1.0f;
                    }
                }
                if (io.finite) { io.finite[w] = 1; }
                return;
            }

            const PeachModel& m = static_cast<const PeachModel*>(io.models)[io.uniform_model ? 0 : w];

            // Newton free joint: position, quaternion xyzw, then the COM velocity and the angular velocity in the world frame
            quad::RobotState s{};
            s.pose.position = load3(io.joint_q + fq);
            s.pose.orientation = math::Quaternionf{io.joint_q[fq + 6], io.joint_q[fq + 3], io.joint_q[fq + 4], io.joint_q[fq + 5]}.normalized();
            const math::Vector3f newton_com = load3(params + PARAM_NEWTON_COM);
            const math::Vector3f omega_world = load3(io.joint_qd + fd + 3);
            const math::Vector3f v_origin_world = load3(io.joint_qd + fd) - omega_world.cross(s.pose.orientation.to_world(newton_com));
            s.state.base_velocity = math::Motion6f{s.pose.orientation.to_body(omega_world), s.pose.orientation.to_body(v_origin_world)};

            quad::Command cmd{};
            for (int i = 0; i < 12; ++i) {
                const int l = i / 3;
                const int j = i % 3;
                const float q = io.joint_q[lq[i]];
                s.state.q[l][j] = q;
                s.state.qd[l][j] = io.joint_qd[ld[i]];
                const float ke = io.joint_target_ke ? io.joint_target_ke[ld[i]] : 0.0f;
                const float kd = io.joint_target_kd ? io.joint_target_kd[ld[i]] : 0.0f;
                const float q_des = io.joint_target_q ? io.joint_target_q[lq[i]] : q;
                const float qd_des = io.joint_target_qd ? io.joint_target_qd[ld[i]] : 0.0f;
                const float tau_ff = io.joint_f ? io.joint_f[ld[i]] : 0.0f;
                cmd.joint[i] = {q_des, qd_des, ke, kd, tau_ff};
            }

            // The segment of each sphere is stored as int32 bits, so the floats of a world are BodySphere values
            const quad::BodySphere* spheres = reinterpret_cast<const quad::BodySphere*>(io.spheres) + static_cast<std::size_t>(MAX_SPHERES) * w;
            const int sphere_count = cs.body_collisions ? io.sphere_count[w] : 0;

            const fs::contact::HuntCrossley contact{cs.stiffness, cs.damping, params[PARAM_FRICTION], cs.slip_velocity, cs.epsilon};

            quad::BodyWrench wrenches[SEGMENTS];
            int wrench_count = 0;
            if (io.body_f != nullptr && io.seg_body != nullptr && io.seg_com != nullptr) {
                const int* sb = io.seg_body + SEGMENTS * w;
                const float* sc = io.seg_com + 3 * SEGMENTS * w;
                for (int seg = 0; seg < SEGMENTS; ++seg) {
                    const int b = sb[seg];
                    if (b < 0) { continue; }
                    const float* bf = io.body_f + 6 * static_cast<std::size_t>(b);
                    if (bf[0] != 0.0f || bf[1] != 0.0f || bf[2] != 0.0f || bf[3] != 0.0f || bf[4] != 0.0f || bf[5] != 0.0f) {
                        wrenches[wrench_count++] = quad::BodyWrench{
                            seg,
                            math::Vector3f{sc[3 * seg + 0], sc[3 * seg + 1], sc[3 * seg + 2]},
                            math::Vector3f{bf[0], bf[1], bf[2]},
                            math::Vector3f{bf[3], bf[4], bf[5]},
                        };
                    }
                }
            }

            math::Vector3f slot_force[SLOTS];
            math::Vector3f slot_normal[SLOTS];
            for (int k = 0; k < SLOTS; ++k) {
                slot_force[k] = math::Vector3f{0.0f, 0.0f, 0.0f};
                slot_normal[k] = math::Vector3f{0.0f, 0.0f, 1.0f};
            }

            const quad::RobotState start = s;
            bool finite = true;
            for (int sub = 0; sub < io.substeps; ++sub) {
                const auto record = [&](int slot, const fs::contact::Sample& c) {
                    if (c.active) {
                        slot_force[slot] = slot_force[slot] + c.force;
                        slot_normal[slot] = c.normal;
                    }
                };
                const quad::Step r = m.step(s, cmd, terrain.field, contact, spheres, sphere_count, wrench_count ? wrenches : nullptr, wrench_count, io.h, [&](int i, const fs::contact::Sample& c) { record(SLOT_SPHERE + i, c); });
                for (int l = 0; l < quad::LEGS; ++l) { record(SLOT_FOOT + l, r.contacts[l]); }
                s = r.next;
                if (!is_state_finite(s)) {
                    finite = false;
                    break;
                }
            }
            if (!finite) { s = start; }

            const math::Vector3f omega_out = s.pose.orientation.to_world(s.state.base_velocity.angular);
            const math::Vector3f v_com_out = s.pose.orientation.to_world(s.state.base_velocity.linear) + omega_out.cross(s.pose.orientation.to_world(newton_com));
            const math::Quaternionf& r = s.pose.orientation;
            float* q_out = io.joint_q_out + fq;
            float* qd_out = io.joint_qd_out + fd;
            q_out[0] = s.pose.position.x; q_out[1] = s.pose.position.y; q_out[2] = s.pose.position.z;
            q_out[3] = r.x; q_out[4] = r.y; q_out[5] = r.z; q_out[6] = r.w;
            qd_out[0] = v_com_out.x; qd_out[1] = v_com_out.y; qd_out[2] = v_com_out.z;
            qd_out[3] = omega_out.x; qd_out[4] = omega_out.y; qd_out[5] = omega_out.z;
            for (int i = 0; i < 12; ++i) {
                io.joint_q_out[lq[i]] = s.state.q[i / 3][i % 3];
                io.joint_qd_out[ld[i]] = s.state.qd[i / 3][i % 3];
            }

            const float inv = 1.0f / static_cast<float>(io.substeps);
            if (io.contact_f) {
                float* f = io.contact_f + static_cast<std::size_t>(6) * SLOTS * w;
                for (int k = 0; k < SLOTS; ++k) {
                    const math::Vector3f fk = finite ? slot_force[k] * inv : math::Vector3f{0.0f, 0.0f, 0.0f};
                    f[6 * k + 0] = fk.x; f[6 * k + 1] = fk.y; f[6 * k + 2] = fk.z;
                    f[6 * k + 3] = 0.0f; f[6 * k + 4] = 0.0f; f[6 * k + 5] = 0.0f;
                }
            }
            if (io.rigid_contact_normal) {
                float* n = io.rigid_contact_normal + static_cast<std::size_t>(3) * SLOTS * w;
                for (int k = 0; k < SLOTS; ++k) {
                    n[3 * k + 0] = slot_normal[k].x; n[3 * k + 1] = slot_normal[k].y; n[3 * k + 2] = slot_normal[k].z;
                }
            }
            if (io.finite) { io.finite[w] = finite ? 1 : 0; }
        }


        __device__ __forceinline__ quad::Command torque_command(const quad::RobotState& s, const float* tau)
        {
            quad::Command cmd{};
            for (int i = 0; i < 12; ++i) {
                cmd.joint[i] = {s.state.q[i / 3][i % 3], 0.0f, 0.0f, 0.0f, tau[i]};
            }
            return cmd;
        }


        __global__ void diff_step_kernel(DiffArrays io, TerrainView terrain, ContactConfig cs, bool backward)
        {
            const int b = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            if (b >= io.batch) { return; }

            const int w = io.world[b];
            const PeachModel& m = static_cast<const PeachModel*>(io.models)[w];
            const float* params = io.params + static_cast<std::size_t>(PARAMS) * w;
            const quad::BodySphere* spheres = reinterpret_cast<const quad::BodySphere*>(io.spheres) + static_cast<std::size_t>(MAX_SPHERES) * w;
            const int sphere_count = cs.body_collisions ? io.sphere_count[w] : 0;
            const fs::contact::HuntCrossley contact{cs.stiffness, cs.damping, params[PARAM_FRICTION], cs.slip_velocity, cs.epsilon};
            const float* tau = io.tau + 12 * static_cast<std::size_t>(b);
            const int substeps = io.substeps;

            quad::RobotState states[MAX_DIFF_SUBSTEPS + 1];
            math::Vector3f foot_force[quad::LEGS];
            math::Vector3f foot_normal[quad::LEGS];
            for (int l = 0; l < quad::LEGS; ++l) {
                foot_force[l] = math::Vector3f{0.0f, 0.0f, 0.0f};
                foot_normal[l] = math::Vector3f{0.0f, 0.0f, 1.0f};
            }
            states[0] = quad::RobotState::from_array(io.x + quad::NX * static_cast<std::size_t>(b));
            bool finite = is_state_finite(states[0]);
            for (int k = 0; k < substeps; ++k) {
                const quad::Step r = m.step(states[k], torque_command(states[k], tau), terrain.field, contact, spheres, sphere_count, io.h);
                states[k + 1] = r.next;
                for (int l = 0; l < quad::LEGS; ++l) {
                    if (r.contacts[l].active) {
                        foot_force[l] = foot_force[l] + r.contacts[l].force;
                        foot_normal[l] = r.contacts[l].normal;
                    }
                }
                finite = finite && is_state_finite(states[k + 1]);
            }

            if (!backward) {
                const quad::RobotState& out_state = finite ? states[substeps] : states[0];
                out_state.to_array(io.x_out + quad::NX * static_cast<std::size_t>(b));
                if (io.foot_force_out) {
                    // as the solver step reports the foot forces : the mean over the substeps, zero if the step is not finite
                    const float inv = finite ? 1.0f / static_cast<float>(substeps) : 0.0f;
                    float* f = io.foot_force_out + 3 * quad::LEGS * static_cast<std::size_t>(b);
                    for (int l = 0; l < quad::LEGS; ++l) {
                        const math::Vector3f fl = foot_force[l] * inv;
                        f[3 * l + 0] = fl.x; f[3 * l + 1] = fl.y; f[3 * l + 2] = fl.z;
                    }
                }
                if (io.foot_normal_out) {
                    float* n = io.foot_normal_out + 3 * quad::LEGS * static_cast<std::size_t>(b);
                    for (int l = 0; l < quad::LEGS; ++l) { n[3 * l + 0] = foot_normal[l].x; n[3 * l + 1] = foot_normal[l].y; n[3 * l + 2] = foot_normal[l].z; }
                }
                return;
            }

            float* x_gradient = io.x_gradient + quad::NX * static_cast<std::size_t>(b);
            float* tau_gradient = io.tau_gradient + 12 * static_cast<std::size_t>(b);
            if (!finite) {
                for (int i = 0; i < quad::NX; ++i) { x_gradient[i] = 0.0f; }
                for (int i = 0; i < 12; ++i) { tau_gradient[i] = 0.0f; }
                return;
            }

            quad::RobotState g = quad::RobotState::from_array(io.x_out_gradient + quad::NX * static_cast<std::size_t>(b));
            math::Vector3f fg[quad::LEGS];
            const math::Vector3f* fg_pointer = nullptr;
            if (io.foot_force_gradient) {
                // each substep force enters the mean with weight 1 / substeps
                const float* f = io.foot_force_gradient + 3 * quad::LEGS * static_cast<std::size_t>(b);
                const float inv = 1.0f / static_cast<float>(substeps);
                for (int l = 0; l < quad::LEGS; ++l) { fg[l] = math::Vector3f{f[3 * l] * inv, f[3 * l + 1] * inv, f[3 * l + 2] * inv}; }
                fg_pointer = fg;
            }
            float tg[12] = {};
            for (int k = substeps - 1; k >= 0; --k) {
                quad::adjoint::StepGradient sg = quad::adjoint::StepGradient::zero();
                quad::adjoint::step(m, states[k], torque_command(states[k], tau), terrain.field, contact, spheres, sphere_count, nullptr, 0, io.h, g, sg, fg_pointer);
                g = sg.state;
                for (int i = 0; i < 12; ++i) { tg[i] += sg.command.joint[i].tau_ff; }
            }
            g.to_array(x_gradient);
            for (int i = 0; i < 12; ++i) { tau_gradient[i] = tg[i]; }
        }

    } // namespace


    std::size_t model_bytes()
    {
        return sizeof(PeachModel);
    }


    void build_models(const float* params, int world_count, float h, float implicit_kd, float joint_friction, float joint_limit_ke, float joint_limit_kd, void* out)
    {
        PeachModel* models = static_cast<PeachModel*>(out);
        for (int w = 0; w < world_count; ++w) {
            const float* p = params + static_cast<std::size_t>(PARAMS) * w;
            PeachModel m{};
            m.bodies.base = body_from(p);
            float home[quad::LEGS][3];
            for (int l = 0; l < quad::LEGS; ++l) {
                const float* lp = p + BODY_PARAMS + LEG_PARAMS * l;
                quad::Leg& leg = m.bodies.legs[l];
                for (int j = 0; j < 3; ++j) {
                    leg.offset[j] = math::Vector3f{lp[LEG_OFFSETS_BASE + 3 * j + 0], lp[LEG_OFFSETS_BASE + 3 * j + 1], lp[LEG_OFFSETS_BASE + 3 * j + 2]};
                    leg.inertia[j] = body_from(lp + LEG_BODIES_BASE + BODY_PARAMS * j);
                }
                const float* rest = lp + LEG_REST_BASE;
                for (int j = 0; j < 3; ++j) {
                    leg.armature[j] = rest[LEG_ARMATURE_OFFSET + j];
                    leg.damping[j] = rest[LEG_DAMPING_OFFSET + j];
                    m.joint_limits[l][j] = fs::joint::Limits::from_velocity_limit(
                        rest[LEG_LOWER_OFFSET + j],
                        rest[LEG_UPPER_OFFSET + j],
                        rest[LEG_VELOCITY_OFFSET + j],
                        rest[LEG_EFFORT_OFFSET + j]
                    );
                    home[l][j] = p[PARAM_HOME_Q + 3 * l + j];
                }
                leg.foot_in_calf = math::Vector3f{rest[LEG_FOOT_OFFSET], rest[LEG_FOOT_OFFSET + 1], rest[LEG_FOOT_OFFSET + 2]};
            }
            m.gravity = math::Vector3f{p[PARAM_GRAVITY], p[PARAM_GRAVITY + 1], p[PARAM_GRAVITY + 2]};
            m.foot_radius = p[PARAM_FOOT_RADIUS];
            m.joint_friction = quad::JointFriction::of(joint_friction);
            m.joint_stops = {joint_limit_ke, joint_limit_kd};
            models[w] = m.with_implicit_distance_contact(home, h, implicit_kd);
        }
    }


    void terrain_lengths(int columns, int rows, float spacing, float voxel, std::int64_t layers, std::int64_t* points, std::int64_t* distances)
    {
        *points = static_cast<std::int64_t>(fs::terrain::HeightField::points_length(columns, rows));
        *distances = static_cast<std::int64_t>(fs::terrain::DistanceField::distances_length(columns, rows, spacing, voxel, static_cast<std::size_t>(layers)));
    }


    TerrainArrays build_terrain(const float* heights, int columns, int rows, float spacing, float origin_x, float origin_y, float riser, float voxel, float bottom, std::int64_t layers, float radius, float* points, float* distances, void* stream)
    {
        if (columns < 2 || rows < 2 || spacing <= 0.0f || voxel <= 0.0f || voxel > spacing || layers < 2) {
            throw std::invalid_argument("terrain requires columns >= 2, rows >= 2, 0 < voxel <= spacing, layers >= 2");
        }
        const fs::terrain::DistanceField f = fs::terrain::build_on_device(
            heights, static_cast<std::size_t>(columns), static_cast<std::size_t>(rows), spacing, origin_x, origin_y, riser, bottom, voxel,
            static_cast<std::size_t>(layers), radius, points, distances, static_cast<cudaStream_t>(stream));
        cuda_check(cudaGetLastError(), "build_on_device");
        TerrainArrays t{};
        t.origin_x = f.field.origin[0];
        t.origin_y = f.field.origin[1];
        t.spacing = f.field.spacing;
        t.columns = static_cast<std::int64_t>(f.field.columns);
        t.rows = static_cast<std::int64_t>(f.field.rows);
        t.points = f.field.points;
        t.bottom = f.bottom;
        t.voxel = f.voxel;
        t.voxels_x = static_cast<std::int64_t>(f.voxels_x);
        t.voxels_y = static_cast<std::int64_t>(f.voxels_y);
        t.layers = static_cast<std::int64_t>(f.layers);
        t.distances = f.distances;
        return t;
    }


    namespace {

        TerrainView terrain_view(const TerrainArrays& t)
        {
            TerrainView terrain{};
            terrain.field = fs::terrain::DistanceField{
                {{t.origin_x, t.origin_y}, t.spacing, static_cast<std::size_t>(t.columns), static_cast<std::size_t>(t.rows), t.points},
                t.bottom, t.voxel, static_cast<std::size_t>(t.voxels_x), static_cast<std::size_t>(t.voxels_y), static_cast<std::size_t>(t.layers), t.distances
            };
            return terrain;
        }


        void launch_diff(const DiffArrays& io, const TerrainArrays& t, const ContactConfig& contact, void* stream, bool backward)
        {
            if (io.batch <= 0) { return; }
            if (io.substeps < 1 || io.substeps > MAX_DIFF_SUBSTEPS) { throw std::invalid_argument("diff_step: substeps must be in [1, MAX_DIFF_SUBSTEPS]"); }
            const int block = 64;
            const int blocks = (io.batch + block - 1) / block;
            diff_step_kernel<<<blocks, block, 0, static_cast<cudaStream_t>(stream)>>>(io, terrain_view(t), contact, backward);
            cuda_check(cudaGetLastError(), backward ? "diff_step_backward" : "diff_step");
        }

    } // namespace


    void step(const StepArrays& io, const TerrainArrays& t, const ContactConfig& contact, void* stream)
    {
        if (io.world_count <= 0) { return; }
        const int blocks = (io.world_count + BLOCK_SIZE - 1) / BLOCK_SIZE;
        step_kernel<<<blocks, BLOCK_SIZE, 0, static_cast<cudaStream_t>(stream)>>>(io, terrain_view(t), contact);
        cuda_check(cudaGetLastError(), "step_kernel");
    }


    void diff_step(const DiffArrays& io, const TerrainArrays& t, const ContactConfig& contact, void* stream)
    {
        launch_diff(io, t, contact, stream, false);
    }


    void diff_step_backward(const DiffArrays& io, const TerrainArrays& t, const ContactConfig& contact, void* stream)
    {
        launch_diff(io, t, contact, stream, true);
    }

} // namespace newton_peach
