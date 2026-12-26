// =================================================================================================
// newton_peach.hpp
//
// Date : 2026-12-26
// Created by : Marina NELSON
//
// This file declares the Newton peach solver bridge: per-world parameter layout, terrain and step
// buffer descriptors, model building, forward stepping, and differentiable adjoint entry points.
//
// =================================================================================================

#pragma once

#include <cstddef>
#include <cstdint>


namespace newton_peach {

    inline constexpr int LEGS = 4;
    /// Total moving segments per world: base (0) plus 12 leg segments (1..12).
    inline constexpr int SEGMENTS = 1 + LEGS * 3;
    /// Body spheres of one world at most, besides the feet.
    inline constexpr int MAX_SPHERES = 64;
    /// Floats per body sphere: segment (-1 unused, 0 base, 1 + 3 leg + joint for hip, thigh, calf), center xyz in the segment frame, radius.
    inline constexpr int SPHERE_FLOATS = 5;
    /// Contact slots of one world: the feet, then the body spheres.
    inline constexpr int SLOTS = LEGS + MAX_SPHERES;
    inline constexpr int SLOT_FOOT = 0;
    inline constexpr int SLOT_SPHERE = LEGS;

    /// Floats per world in the model parameters, in the order of newton_peach/model.py.
    inline constexpr int BODY_PARAMS = 10;                           // mass, com xyz, inertia about the com xx yy zz xy xz yz
    inline constexpr int LEG_OFFSETS_BASE = 0;                       // hip, thigh, calf joint offsets (3 x 3)
    inline constexpr int LEG_BODIES_BASE = 9;                        // hip, thigh, calf rigid bodies (3 x BODY_PARAMS)
    inline constexpr int LEG_REST_BASE = LEG_BODIES_BASE + 3 * BODY_PARAMS;
    inline constexpr int LEG_ARMATURE_OFFSET = 0;                    // 3 floats
    inline constexpr int LEG_DAMPING_OFFSET = 3;                     // 3 floats
    inline constexpr int LEG_FOOT_OFFSET = 6;                        // 3 floats (foot center in calf frame)
    inline constexpr int LEG_LOWER_OFFSET = 9;                       // 3 floats
    inline constexpr int LEG_UPPER_OFFSET = 12;                      // 3 floats
    inline constexpr int LEG_EFFORT_OFFSET = 15;                     // 3 floats
    inline constexpr int LEG_VELOCITY_OFFSET = 18;                   // 3 floats
    inline constexpr int LEG_PARAMS = LEG_REST_BASE + 21;
    inline constexpr int PARAM_GRAVITY = BODY_PARAMS + LEGS * LEG_PARAMS;
    inline constexpr int PARAM_FOOT_RADIUS = PARAM_GRAVITY + 3;
    inline constexpr int PARAM_HOME_Q = PARAM_FOOT_RADIUS + 1;
    inline constexpr int PARAM_NEWTON_COM = PARAM_HOME_Q + 12;
    inline constexpr int PARAM_FRICTION = PARAM_NEWTON_COM + 3;
    inline constexpr int PARAMS = PARAM_FRICTION + 1;

    struct ContactConfig {
        float stiffness = 26500.0f;
        float damping = 5.0f;
        float slip_velocity = 0.1f;
        float epsilon = 1.0e-4f;
        int body_collisions = 1;
        float joint_friction = 0.0f;  // applied when the models are built: call build_models again after a change
    };

    struct TerrainArrays {
        float origin_x = 0.0f;
        float origin_y = 0.0f;
        float spacing = 0.0f;
        std::int64_t columns = 0;
        std::int64_t rows = 0;
        const float* points = nullptr;
        float bottom = 0.0f;
        float voxel = 0.0f;
        std::int64_t voxels_x = 0;
        std::int64_t voxels_y = 0;
        std::int64_t layers = 0;
        const float* distances = nullptr;
    };

    /// Device pointers of one step. Leg index arrays are per world, in peach order (FR, FL, RR, RL) x (hip, thigh, calf).
    struct StepArrays {
        int world_count = 0;
        const void* models = nullptr;
        const float* params = nullptr;             // [world_count, PARAMS]
        const float* spheres = nullptr;            // [world_count, MAX_SPHERES, SPHERE_FLOATS]
        const int* sphere_count = nullptr;         // [world_count]
        const int* free_q_start = nullptr;         // [world_count] joint_q start of the free joint
        const int* free_qd_start = nullptr;        // [world_count] joint_qd start of the free joint
        const int* leg_q = nullptr;                // [world_count, 12] joint_q index of each leg joint
        const int* leg_qd = nullptr;               // [world_count, 12] joint_qd index of each leg joint
        const int* seg_body = nullptr;             // [world_count, SEGMENTS] Newton body index of each moving segment, or -1
        const float* seg_com = nullptr;            // [world_count, SEGMENTS, 3] Newton body_com in segment frame
        const float* body_f = nullptr;             // [body_count, 6] world-frame wrench at body COM, may be null
        const float* joint_q = nullptr;
        const float* joint_qd = nullptr;
        const float* joint_f = nullptr;            // [dofs], may be null
        const float* joint_target_q = nullptr;     // [coords], may be null
        const float* joint_target_qd = nullptr;    // [dofs], may be null
        const float* joint_target_ke = nullptr;    // [dofs], may be null
        const float* joint_target_kd = nullptr;    // [dofs], may be null
        const std::uint8_t* active = nullptr;      // [world_count], may be null; inactive worlds copy their state
        float* joint_q_out = nullptr;
        float* joint_qd_out = nullptr;
        float* contact_f = nullptr;                // [world_count * SLOTS, 6] force on the robot (world) and zero torque, may be null
        float* rigid_contact_normal = nullptr;     // [world_count * SLOTS, 3], may be null
        std::uint8_t* finite = nullptr;            // [world_count], may be null
        float h = 0.005f;
        int substeps = 1;
        int uniform_model = 0;                     // test switch: every world reads model 0
    };

    /// Device pointers of a differentiable batch of steps. Each row runs `substeps` peach steps of one world from a
    /// peach RobotState (RobotState::to_array layout, 37 floats) with joint torques held over the substeps.
    struct DiffArrays {
        int batch = 0;
        const void* models = nullptr;
        const float* params = nullptr;       // [world_count, PARAMS]
        const float* spheres = nullptr;      // [world_count, MAX_SPHERES, SPHERE_FLOATS]
        const int* sphere_count = nullptr;   // [world_count]
        const int* world = nullptr;          // [batch] world of each row
        const float* x = nullptr;            // [batch, 37]
        const float* tau = nullptr;          // [batch, 12] joint torques in peach order
        float* x_out = nullptr;              // [batch, 37]
        const float* x_out_gradient = nullptr;  // [batch, 37], backward only
        float* x_gradient = nullptr;         // [batch, 37], backward only, written
        float* tau_gradient = nullptr;       // [batch, 12], backward only, written
        float* foot_force_out = nullptr;     // [batch, 4, 3] contact force of each foot (peach leg order, world frame), mean over the substeps; forward, optional
        const float* foot_force_gradient = nullptr;  // [batch, 4, 3] gradient on foot_force_out; backward, optional
        float* foot_normal_out = nullptr;    // [batch, 4, 3] last active contact normal of each foot, (0, 0, 1) if none, as the solver reports it; forward, optional
        float h = 0.0025f;
        int substeps = 1;
    };

    /// Largest number of substeps of one differentiable step.
    inline constexpr int MAX_DIFF_SUBSTEPS = 8;

    /// Runs the differentiable steps forward.
    void diff_step(const DiffArrays& io, const TerrainArrays& terrain, const ContactConfig& contact, void* stream);

    /// Writes the gradients on x and tau from the gradient on x_out. Rows with a non-finite state get zero gradients.
    void diff_step_backward(const DiffArrays& io, const TerrainArrays& terrain, const ContactConfig& contact, void* stream);

    /// Size in bytes of one peach model.
    std::size_t model_bytes();

    /// Builds the peach models of all worlds on the host from params (host, [world_count, PARAMS]) into out (host, world_count x model_bytes()).
    void build_models(const float* params, int world_count, float h, float implicit_kd, float joint_friction, float joint_limit_ke, float joint_limit_kd, void* out);

    /// Number of floats of the points and distances arrays of a distance field.
    void terrain_lengths(int columns, int rows, float spacing, float voxel, std::int64_t layers, std::int64_t* points, std::int64_t* distances);

    /// Builds a distance field from device heights (row order) into device points and distances arrays.
    TerrainArrays build_terrain(const float* heights, int columns, int rows, float spacing, float origin_x, float origin_y, float riser, float voxel, float bottom, std::int64_t layers, float radius, float* points, float* distances, void* stream);

    /// Substeps of every world.
    void step(const StepArrays& io, const TerrainArrays& terrain, const ContactConfig& contact, void* stream);

} // namespace newton_peach
