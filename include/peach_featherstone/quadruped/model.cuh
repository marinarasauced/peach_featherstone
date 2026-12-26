// =================================================================================================
// model.cuh
//
// Date : 2026-12-19
// Created by : Marina NELSON
//
// This file contains the quadruped model with its rigid bodies, joint limits, feet, and contact,
// and one simulation step.
//
// =================================================================================================

#pragma once

#include <cmath>
#include <concepts>
#include <type_traits>

#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/symmetric3.hpp"
#include "peach_math/algebra_linear/symmetric6.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/contact/contact.cuh"
#include "peach_featherstone/joint.cuh"
#include "peach_featherstone/quadruped/bodies.cuh"
#include "peach_featherstone/quadruped/foot.cuh"
#include "peach_featherstone/quadruped/leg.cuh"
#include "peach_featherstone/quadruped/mass.cuh"
#include "peach_featherstone/quadruped/segment.cuh"
#include "peach_featherstone/quadruped/sphere.cuh"
#include "peach_featherstone/quadruped/wrench.cuh"
#include "peach_featherstone/quadruped/state.cuh"
#include "peach_featherstone/rigid_body_inertia.cuh"
#include "peach_featherstone/terrain.cuh"


namespace peach::featherstone::quadruped {

    /**
     * @brief Results of one step.
     * 
     * @details
     * The torque of each joint during the step is in newton meters : the actuator torque minus the joint friction and the soft joint stops.
     * The contact of each foot is at the start of the step.
     * The velocity of each foot center is in the world frame in meters per second and is at the start of the step.
     */
    struct Step {

        RobotState next;
        float torques[LEGS][3];
        contact::Sample contacts[LEGS];
        peach::math::Vector3f foot_velocity[LEGS];
    };


    /**
     * @brief Compile-time switches controlling optional joint forces in @ref BasicModel::step.
     */
    struct StepOptions {
        bool joint_friction = false;
        bool joint_stops = false;
    };


    /// Empty tag when compile-time joint friction is disabled.
    struct NoJointFriction {};


    /**
     * @brief Smooth Coulomb joint friction parameters: -torque * tanh(qd * inverse_velocity).
     */
    struct JointFriction {
        float torque = 0.0f;
        float velocity = 0.02f;
        float inverse_velocity = 50.0f;

        __host__ __device__ __forceinline__ static constexpr JointFriction of(
            float torque,
            float velocity = 0.02f
        )
        {
            return {torque, velocity, 1.0f / velocity};
        }
    };


    /// Empty tag when compile-time soft joint stops are disabled.
    struct NoJointStops {};


    /**
     * @brief Implicit spring-damper stop parameters acting outside joint position limits.
     */
    struct JointStops {
        float stiffness = 0.0f;
        float damping = 0.0f;
    };


    /**
     * @brief Robot with its rigid bodies, joint limits, and feet.
     * 
     * @tparam Options Compile-time switches for optional joint friction and soft joint stops.
     * 
     * @details
     * The gravity is in the world frame in meters per second squared.
     * The foot radius is in meters.
     * The inverse foot mass is the inverse of the mass of each foot along the vertical in 1 / kg.
     * It makes the contact implicit in the step, and zero gives the plain contact.
     * The inverse foot mass matrix holds the inverse mass of each foot along every direction of the base frame, for a distance terrain only.
     * The base inverse mass in 1 / kg makes the contact of a sphere on the base implicit.
     * A sphere on a leg uses the inverse mass of the foot of its leg.
     * When enabled via @p Options, joint friction is a smooth Coulomb torque -torque * tanh(qd / velocity), implicit in its slope,
     * and joint stops are an implicit spring-damper outside the joint position limits.
     */
    template <StepOptions Options = StepOptions{}>
    struct BasicModel {

        static constexpr StepOptions options = Options;

        Bodies bodies;
        peach::math::Vector3f gravity;
        joint::Limits joint_limits[LEGS][3];
        float foot_radius;
        float foot_inverse_mass[LEGS];
        peach::math::Symmetric3f foot_inverse_mass_matrix[LEGS] = {};
        float base_inverse_mass = 0.3f;

        [[no_unique_address]] std::conditional_t<Options.joint_friction, JointFriction, NoJointFriction> joint_friction{};
        [[no_unique_address]] std::conditional_t<Options.joint_stops, JointStops, NoJointStops> joint_stops{};


        /**
         * @brief Copies this model to a different compile-time @ref StepOptions instantiation.
         */
        template <StepOptions Target>
        __host__ __device__ BasicModel<Target> with_options() const
        {
            BasicModel<Target> out{};

            out.bodies = bodies;
            out.gravity = gravity;
            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    out.joint_limits[l][j] = joint_limits[l][j];
                }
                out.foot_inverse_mass[l] = foot_inverse_mass[l];
                out.foot_inverse_mass_matrix[l] = foot_inverse_mass_matrix[l];
            }
            out.foot_radius = foot_radius;
            out.base_inverse_mass = base_inverse_mass;
            if constexpr (Options.joint_friction && Target.joint_friction) {
                out.joint_friction = joint_friction;
            }
            if constexpr (Options.joint_stops && Target.joint_stops) {
                out.joint_stops = joint_stops;
            }

            return out;
        }


        /**
         * @brief Returns a copy of this model with compile-time smooth Coulomb joint friction enabled.
         */
        __host__ __device__ BasicModel<StepOptions{.joint_friction = true, .joint_stops = Options.joint_stops}> with_joint_friction(
            float torque,
            float velocity = 0.02f
        ) const
        {
            auto out = with_options<StepOptions{.joint_friction = true, .joint_stops = Options.joint_stops}>();
            out.joint_friction = JointFriction::of(torque, velocity);
            return out;
        }


        /**
         * @brief Returns a copy of this model with compile-time implicit soft joint stops enabled.
         */
        __host__ __device__ BasicModel<StepOptions{.joint_friction = Options.joint_friction, .joint_stops = true}> with_joint_stops(
            float stiffness,
            float damping
        ) const
        {
            auto out = with_options<StepOptions{.joint_friction = Options.joint_friction, .joint_stops = true}>();
            out.joint_stops = {stiffness, damping};
            return out;
        }


        /**
         * @brief Returns this model with the implicit contact using the inverse foot masses at the joint positions.
         * 
         * @param q Joint positions in radians.
         * @param h Step size in seconds.
         * @param kd Velocity gain of the actuators.
         * 
         * @return The model.
         */
        __host__ __device__ BasicModel with_implicit_contact(
            const float (&q)[LEGS][3],
            float h,
            float kd
        ) const
        {
            BasicModel m = *this;
            foot_inverse_masses(q, h, kd, m.foot_inverse_mass);

            return m;
        }


        /**
         * @brief Returns this model with the implicit contact on a distance terrain using the inverse foot mass matrices at the joint positions.
         * 
         * @param q Joint positions in radians.
         * @param h Step size in seconds.
         * @param kd Velocity gain of the actuators.
         * 
         * @return The model.
         */
        __host__ __device__ BasicModel with_implicit_distance_contact(
            const float (&q)[LEGS][3],
            float h,
            float kd
        ) const
        {
            BasicModel m = *this;
            foot_inverse_mass_matrices(q, h, kd, m.foot_inverse_mass_matrix);

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {

                m.foot_inverse_mass[l] = m.foot_inverse_mass_matrix[l].zz;
            }

            return m;
        }


        /**
         * @brief Computes the inverse of the reflected mass of each foot along the vertical.
         * 
         * @param q Joint positions in radians.
         * @param h Step size in seconds.
         * @param kd Velocity gain of the actuators.
         * @param[out] inverse_mass_out Inverse reflected mass of each foot in 1 / kg.
         */
        __host__ __device__ void foot_inverse_masses(
            const float (&q)[LEGS][3],
            float h,
            float kd,
            float* inverse_mass_out
        ) const
        {
            LegTransforms transforms[LEGS];

            const MassFactor factor = implicit_factor(q, h, kd, transforms);

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {

                const FootForce up = FootForce::along(bodies.legs[l], transforms[l], l, {0.0f, 0.0f, 1.0f});

                inverse_mass_out[l] = fmaxf(up.power(factor.solve(up.base, up.tau), l), 0.0f);
            }
        }


        /**
         * @brief Computes the inverse of the reflected mass matrix of each foot in the base frame.
         * 
         * @details
         * The inverse reflected mass along a unit vector n of the base frame is `n^T W n`.
         * 
         * @param q Joint positions in radians.
         * @param h Step size in seconds.
         * @param kd Velocity gain of the actuators.
         * @param[out] inverse_mass_out Inverse reflected mass matrix W of each foot in 1 / kg.
         */
        __host__ __device__ void foot_inverse_mass_matrices(
            const float (&q)[LEGS][3],
            float h,
            float kd,
            peach::math::Symmetric3f* inverse_mass_out
        ) const
        {
            LegTransforms transforms[LEGS];

            const MassFactor factor = implicit_factor(q, h, kd, transforms);

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {

                const FootForce x = FootForce::along(bodies.legs[l], transforms[l], l, {1.0f, 0.0f, 0.0f});
                const FootForce y = FootForce::along(bodies.legs[l], transforms[l], l, {0.0f, 1.0f, 0.0f});
                const FootForce z = FootForce::along(bodies.legs[l], transforms[l], l, {0.0f, 0.0f, 1.0f});
                const GeneralizedAcceleration ax = factor.solve(x.base, x.tau);
                const GeneralizedAcceleration ay = factor.solve(y.base, y.tau);
                const GeneralizedAcceleration az = factor.solve(z.base, z.tau);

                inverse_mass_out[l] = {x.power(ax, l), y.power(ay, l), z.power(az, l), x.power(ay, l), x.power(az, l), y.power(az, l)};
            }
        }


        /**
         * @brief Steps the robot from a state with a joint command on a terrain.
         * 
         * @tparam T Terrain type.
         * @tparam C Contact model type.
         * 
         * @param s Robot state.
         * @param command Joint command.
         * @param terrain Terrain.
         * @param contact Contact model of the feet.
         * @param h Step size in seconds.
         * 
         * @return The state after the step, the joint torques, the foot contacts, and the foot velocities.
         */
        template <typename T, typename C>
        requires (DistanceTerrainModel<T> && DistanceContact<C>) || (!DistanceTerrainModel<T> && HeightTerrainModel<T> && HeightContact<C>)
        __host__ __device__ __forceinline__ Step step(
            const RobotState& s,
            const Command& command,
            const T& terrain,
            const C& contact,
            float h
        ) const
        {
            return step(s, command, terrain, contact, static_cast<const BodySphere*>(nullptr), 0, h);
        }


        /**
         * @brief Steps the robot from a state with a joint command on a terrain, with collision spheres on its bodies.
         * 
         * @details
         * Each sphere touches the terrain with the same contact model as the feet.
         * The foot contacts come first, then the spheres in their order.
         * 
         * @tparam T Terrain type.
         * @tparam C Contact model type.
         * 
         * @param s Robot state.
         * @param command Joint command.
         * @param terrain Terrain.
         * @param contact Contact model of the feet and the spheres.
         * @param spheres Collision spheres, or null if there are none.
         * @param sphere_count Number of collision spheres.
         * @param h Step size in seconds.
         * @param[out] sphere_contacts_out Contact of each sphere at the start of the step, or null.
         * 
         * @return The state after the step, the joint torques, the foot contacts, and the foot velocities.
         */
        template <typename T, typename C>
        requires (DistanceTerrainModel<T> && DistanceContact<C>) || (!DistanceTerrainModel<T> && HeightTerrainModel<T> && HeightContact<C>)
        __host__ __device__ __forceinline__ Step step(
            const RobotState& s,
            const Command& command,
            const T& terrain,
            const C& contact,
            const BodySphere* spheres,
            int sphere_count,
            float h,
            contact::Sample* sphere_contacts_out = nullptr
        ) const
        {
            return step(s, command, terrain, contact, spheres, sphere_count, static_cast<const BodyWrench*>(nullptr), 0, h, sphere_contacts_out);
        }


        /**
         * @brief Steps the robot with collision spheres and applied wrenches on its bodies.
         * 
         * @details
         * The applied wrenches, such as pushes, add to the contact forces on their bodies.
         * 
         * @tparam T Terrain type.
         * @tparam C Contact model type.
         * 
         * @param s Robot state.
         * @param command Joint command.
         * @param terrain Terrain.
         * @param contact Contact model of the feet and the spheres.
         * @param spheres Collision spheres, or null if there are none.
         * @param sphere_count Number of collision spheres.
         * @param wrenches Applied wrenches, or null if there are none.
         * @param wrench_count Number of applied wrenches.
         * @param h Step size in seconds.
         * @param[out] sphere_contacts_out Contact of each sphere at the start of the step, or null.
         * 
         * @return The state after the step, the joint torques, the foot contacts, and the foot velocities.
         */
        template <typename T, typename C>
        requires (DistanceTerrainModel<T> && DistanceContact<C>) || (!DistanceTerrainModel<T> && HeightTerrainModel<T> && HeightContact<C>)
        __host__ __device__ __forceinline__ Step step(
            const RobotState& s,
            const Command& command,
            const T& terrain,
            const C& contact,
            const BodySphere* spheres,
            int sphere_count,
            const BodyWrench* wrenches,
            int wrench_count,
            float h,
            contact::Sample* sphere_contacts_out = nullptr
        ) const
        {
            return step(s, command, terrain, contact, spheres, sphere_count, wrenches, wrench_count, h, [sphere_contacts_out](int i, const contact::Sample& c) {
                if (sphere_contacts_out != nullptr) { sphere_contacts_out[i] = c; }
            });
        }


        /**
         * @brief Steps the robot with collision spheres, and passes the contact of each sphere to a function.
         * 
         * @tparam T Terrain type.
         * @tparam C Contact model type.
         * @tparam R Function of the sphere index and its contact.
         * 
         * @param s Robot state.
         * @param command Joint command.
         * @param terrain Terrain.
         * @param contact Contact model of the feet and the spheres.
         * @param spheres Collision spheres, or null if there are none.
         * @param sphere_count Number of collision spheres.
         * @param h Step size in seconds.
         * @param record Function that receives the contact of each sphere.
         * 
         * @return The state after the step, the joint torques, the foot contacts, and the foot velocities.
         */
        template <typename T, typename C, typename R>
        requires ((DistanceTerrainModel<T> && DistanceContact<C>) || (!DistanceTerrainModel<T> && HeightTerrainModel<T> && HeightContact<C>)) && std::invocable<R&, int, const contact::Sample&>
        __host__ __device__ __forceinline__ Step step(
            const RobotState& s,
            const Command& command,
            const T& terrain,
            const C& contact,
            const BodySphere* spheres,
            int sphere_count,
            float h,
            R&& record
        ) const
        {
            return step(s, command, terrain, contact, spheres, sphere_count, static_cast<const BodyWrench*>(nullptr), 0, h, static_cast<R&&>(record));
        }


        /**
         * @brief Steps the robot with collision spheres and applied wrenches, and passes the contact of each sphere to a function.
         * 
         * @details
         * The function is called once per sphere, in order, with the sphere index and its contact at the start of the step.
         * It lets a caller sum or keep the contacts without an array of samples.
         * 
         * @tparam T Terrain type.
         * @tparam C Contact model type.
         * @tparam R Function of the sphere index and its contact.
         * 
         * @param s Robot state.
         * @param command Joint command.
         * @param terrain Terrain.
         * @param contact Contact model of the feet and the spheres.
         * @param spheres Collision spheres, or null if there are none.
         * @param sphere_count Number of collision spheres.
         * @param wrenches Applied wrenches, or null if there are none.
         * @param wrench_count Number of applied wrenches.
         * @param h Step size in seconds.
         * @param record Function that receives the contact of each sphere.
         * 
         * @return The state after the step, the joint torques, the foot contacts, and the foot velocities.
         */
        template <typename T, typename C, typename R>
        requires ((DistanceTerrainModel<T> && DistanceContact<C>) || (!DistanceTerrainModel<T> && HeightTerrainModel<T> && HeightContact<C>)) && std::invocable<R&, int, const contact::Sample&>
        __host__ __device__ __forceinline__ Step step(
            const RobotState& s,
            const Command& command,
            const T& terrain,
            const C& contact,
            const BodySphere* spheres,
            int sphere_count,
            const BodyWrench* wrenches,
            int wrench_count,
            float h,
            R&& record
        ) const
        {
            Step out{};
            LegTransforms transforms[LEGS];

            bodies.transforms(s.state.q, transforms);

            ExternalForces lambda = ExternalForces::zero();

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {

                const Foot f = Foot::from_leg(bodies.legs[l], transforms[l], s.pose, s.state.base_velocity, s.state.qd[l]);

                if constexpr (DistanceTerrainModel<T>) {

                    const terrain::DistanceSample surface = terrain.distance(f.position);
                    const peach::math::Vector3f n = s.pose.orientation.to_body(surface.normal);
                    const float inverse_mass = fmaxf(n.dot(foot_inverse_mass_matrix[l].multiply_vector3(n)), 0.0f);
                    const contact::Sample c = contact.force(surface, f.position, f.velocity, foot_radius, inverse_mass, h);

                    if (c.active) { lambda.leg_forces[l][2] = calf_force(bodies.legs[l], transforms[l], s.pose, -c.normal * foot_radius, c.force); }

                    out.contacts[l] = c;
                }
                else {

                    const terrain::HeightSample surface = terrain.height(f.position.x, f.position.y);
                    const contact::Sample c = contact.force(surface, f.position, f.velocity, foot_radius, foot_inverse_mass[l], h);

                    if (c.active) { lambda.leg_forces[l][2] = calf_force(bodies.legs[l], transforms[l], s.pose, -c.normal * foot_radius, c.force); }

                    out.contacts[l] = c;
                }

                out.foot_velocity[l] = f.velocity;
            }

            for (int i = 0; i < sphere_count; ++i) {
                const BodySphere& sphere = spheres[i];
                contact::Sample c{};

                if (sphere.on_base() || sphere.on_leg()) {
                    const SpherePoint point = sphere_point(sphere, transforms, s.pose, s.state.base_velocity, s.state.qd);

                    if constexpr (DistanceTerrainModel<T>) {
                        const terrain::DistanceSample surface = terrain.distance(point.position);
                        const peach::math::Vector3f n = s.pose.orientation.to_body(surface.normal);
                        const float inverse_mass = sphere.on_base() ? base_inverse_mass : fmaxf(n.dot(foot_inverse_mass_matrix[sphere.leg()].multiply_vector3(n)), 0.0f);

                        c = contact.force(surface, point.position, point.velocity, sphere.radius, inverse_mass, h);
                    }
                    else {
                        const terrain::HeightSample surface = terrain.height(point.position.x, point.position.y);

                        c = contact.force(surface, point.position, point.velocity, sphere.radius, sphere.on_base() ? base_inverse_mass : foot_inverse_mass[sphere.leg()], h);
                    }

                    if (c.active) { add_sphere_force(sphere, transforms, s.pose, c, lambda); }
                }

                record(i, c);
            }

            for (int i = 0; i < wrench_count; ++i) {
                if (wrenches[i].on_base() || wrenches[i].on_leg()) { add_body_wrench(wrenches[i], transforms, s.pose, lambda); }
            }

            float hd[LEGS][3];

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {

                #pragma unroll
                for (int j = 0; j < 3; ++j) {

                    const joint::Command& joint_command = command.joint[3 * l + j];
                    const float qd = s.state.qd[l][j];
                    const joint::Torque torque = joint::torque(joint_limits[l][j], joint_command, s.state.q[l][j], qd);
                    const float kd = torque.saturated ? 0.0f : joint_command.kd;
                    float net_torque = torque.tau;
                    float extra_damping = 0.0f;

                    if constexpr (Options.joint_friction) {
                        if (joint_friction.torque > 0.0f) {
                            const float inv_v = joint_friction.inverse_velocity;
                            const float scaled = qd * inv_v;
                            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                            const float friction_tanh = __tanhf(scaled);
                            #else
                            const float friction_tanh = tanhf(scaled);
                            #endif

                            net_torque -= joint_friction.torque * friction_tanh;
                            extra_damping += joint_friction.torque * (1.0f - friction_tanh * friction_tanh) * inv_v;
                        }
                    }

                    if constexpr (Options.joint_stops) {
                        if (joint_stops.stiffness > 0.0f) {
                            const float q = s.state.q[l][j];
                            const float below = q - joint_limits[l][j].position_lower;
                            const float above = q - joint_limits[l][j].position_upper;
                            const float excess = below < 0.0f ? below : (above > 0.0f ? above : 0.0f);

                            if (excess != 0.0f) {
                                net_torque -= joint_stops.stiffness * (excess + h * qd) + joint_stops.damping * qd;
                                extra_damping += joint_stops.damping + h * joint_stops.stiffness;
                            }
                        }
                    }

                    out.torques[l][j] = net_torque;
                    if constexpr (Options.joint_friction || Options.joint_stops) {
                        hd[l][j] = h * (bodies.legs[l].damping[j] + kd + extra_damping);
                    } else {
                        hd[l][j] = h * (bodies.legs[l].damping[j] + kd);
                    }
                }
            }

            const GeneralizedAcceleration acceleration = bodies.forward_dynamics(transforms, s.state, s.pose.gravity(gravity), out.torques, lambda, hd);

            semi_implicit_euler_step(s.pose, s.state, acceleration, h, out.next.pose, out.next.state);

            return out;
        }

    private:

        /// Generalized force of a unit force on one foot along a direction of the base frame.
        struct FootForce {

            peach::math::Force6f base;
            float tau[LEGS][3] = {};


            __host__ __device__ __forceinline__ static FootForce along(
                const Leg& leg,
                const LegTransforms& transforms,
                int l,
                peach::math::Vector3f direction
            )
            {
                peach::math::Vector3f columns[3];
                const peach::math::Vector3f p = foot_jacobian(leg, transforms, columns);
                FootForce f{{p.cross(direction), direction}};

                f.tau[l][0] = columns[0].dot(direction);
                f.tau[l][1] = columns[1].dot(direction);
                f.tau[l][2] = columns[2].dot(direction);

                return f;
            }


            /// Acceleration of the foot along the direction of this force.
            __host__ __device__ __forceinline__ float power(
                const GeneralizedAcceleration& a,
                int l
            ) const
            {
                return peach::math::power(a.base_acceleration, base) + a.qdd[l][0] * tau[l][0] + a.qdd[l][1] * tau[l][1] + a.qdd[l][2] * tau[l][2];
            }
        };


        /// Factor of the mass matrix with the implicit joint damping, and the leg transforms at the joint positions.
        __host__ __device__ MassFactor implicit_factor(
            const float (&q)[LEGS][3],
            float h,
            float kd,
            LegTransforms (&transforms)[LEGS]
        ) const
        {
            bodies.transforms(q, transforms);

            MassMatrix mass = bodies.mass_matrix(transforms);

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {

                mass.legs[l].xx += h * (bodies.legs[l].damping[0] + kd);
                mass.legs[l].yy += h * (bodies.legs[l].damping[1] + kd);
                mass.legs[l].zz += h * (bodies.legs[l].damping[2] + kd);
            }

            return mass.factor();
        }
    };


    /// Default fast quadruped model with joint friction and soft joint stops compiled out.
    using Model = BasicModel<StepOptions{}>;

    /// Quadruped model with both smooth Coulomb joint friction and implicit soft joint stops enabled.
    using FullModel = BasicModel<StepOptions{.joint_friction = true, .joint_stops = true}>;

    static_assert(std::is_trivially_copyable_v<Model>);
    static_assert(std::is_trivially_copyable_v<FullModel>);


    /**
     * @brief Returns the model of a robot with the plain contact.
     * 
     * @details
     * The joints have no velocity limit.
     * 
     * @param bodies Rigid bodies of the robot.
     * @param gravity Gravitational acceleration in the world frame in meters per second squared.
     * @param foot_radius Foot sphere radius in meters.
     * @param range Joint range per leg and joint in radians.
     * @param torque Joint torque limit per leg and joint in newton meters.
     * 
     * @return The model.
     */
    inline Model make_model(
        const Bodies& bodies,
        peach::math::Vector3f gravity,
        float foot_radius,
        const float (&range)[LEGS][3][2],
        const float (&torque)[LEGS][3]
    )
    {
        Model model{};

        model.bodies = bodies;
        model.gravity = gravity;
        model.foot_radius = foot_radius;

        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                model.joint_limits[l][j] = joint::Limits::from_velocity_limit(range[l][j][0], range[l][j][1], INFINITY, torque[l][j]);
            }
        }

        return model;
    }


    /**
     * @brief Writes the joint positions of a home pose.
     * 
     * @param home_positions Home pose: the position, the quaternion (w, x, y, z), then the joint positions leg by leg.
     * @param[out] q Joint positions per leg in radians.
     */
    inline void home_joint_positions(
        const float* home_positions,
        float (&q)[LEGS][3]
    )
    {
        joints_from_array(home_positions + 7, q);
    }

} // namespace peach::featherstone::quadruped
