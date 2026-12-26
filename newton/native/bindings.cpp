// =================================================================================================
// bindings.cpp
//
// Date : 2026-12-26
// Created by : Marina NELSON
//
// This file binds the newton_peach_ext pybind11 module. Arrays pass as raw device pointers
// (wp.array.ptr) and streams as raw CUDA stream handles (wp.Stream.cuda_stream).
//
// =================================================================================================

#include <cstdint>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "newton_peach.hpp"

namespace py = pybind11;
using namespace newton_peach;

namespace {

    template <typename T>
    T* ptr(std::uintptr_t p) { return reinterpret_cast<T*>(p); }

    py::array_t<std::uint8_t> build_models_py(py::array_t<float, py::array::c_style | py::array::forcecast> params, float h, float implicit_kd, float joint_friction, float joint_limit_ke, float joint_limit_kd)
    {
        if (params.ndim() != 2 || params.shape(1) != PARAMS) {
            throw std::invalid_argument("params must have shape [world_count, " + std::to_string(PARAMS) + "]");
        }
        const int world_count = static_cast<int>(params.shape(0));
        py::array_t<std::uint8_t> out(static_cast<py::ssize_t>(world_count * model_bytes()));
        build_models(params.data(), world_count, h, implicit_kd, joint_friction, joint_limit_ke, joint_limit_kd, out.mutable_data());
        return out;
    }

    py::tuple terrain_lengths_py(int columns, int rows, float spacing, float voxel, std::int64_t layers)
    {
        std::int64_t points = 0;
        std::int64_t distances = 0;
        terrain_lengths(columns, rows, spacing, voxel, layers, &points, &distances);
        return py::make_tuple(points, distances);
    }

} // namespace

PYBIND11_MODULE(newton_peach_ext, m)
{
    m.attr("LEGS") = LEGS;
    m.attr("SEGMENTS") = SEGMENTS;
    m.attr("SLOTS") = SLOTS;
    m.attr("SLOT_FOOT") = SLOT_FOOT;
    m.attr("SLOT_SPHERE") = SLOT_SPHERE;
    m.attr("MAX_SPHERES") = MAX_SPHERES;
    m.attr("SPHERE_FLOATS") = SPHERE_FLOATS;
    m.attr("BODY_PARAMS") = BODY_PARAMS;
    m.attr("LEG_OFFSETS_BASE") = LEG_OFFSETS_BASE;
    m.attr("LEG_BODIES_BASE") = LEG_BODIES_BASE;
    m.attr("LEG_REST_BASE") = LEG_REST_BASE;
    m.attr("LEG_ARMATURE_OFFSET") = LEG_ARMATURE_OFFSET;
    m.attr("LEG_DAMPING_OFFSET") = LEG_DAMPING_OFFSET;
    m.attr("LEG_FOOT_OFFSET") = LEG_FOOT_OFFSET;
    m.attr("LEG_LOWER_OFFSET") = LEG_LOWER_OFFSET;
    m.attr("LEG_UPPER_OFFSET") = LEG_UPPER_OFFSET;
    m.attr("LEG_EFFORT_OFFSET") = LEG_EFFORT_OFFSET;
    m.attr("LEG_VELOCITY_OFFSET") = LEG_VELOCITY_OFFSET;
    m.attr("LEG_PARAMS") = LEG_PARAMS;
    m.attr("PARAM_GRAVITY") = PARAM_GRAVITY;
    m.attr("PARAM_FOOT_RADIUS") = PARAM_FOOT_RADIUS;
    m.attr("PARAM_HOME_Q") = PARAM_HOME_Q;
    m.attr("PARAM_NEWTON_COM") = PARAM_NEWTON_COM;
    m.attr("PARAM_FRICTION") = PARAM_FRICTION;
    m.attr("PARAMS") = PARAMS;

    m.def("model_bytes", &model_bytes);
    m.def("build_models", &build_models_py, py::arg("params"), py::arg("h"), py::arg("implicit_kd"), py::arg("joint_friction") = 0.0f, py::arg("joint_limit_ke") = 0.0f, py::arg("joint_limit_kd") = 0.0f);
    m.def("terrain_lengths", &terrain_lengths_py, py::arg("columns"), py::arg("rows"), py::arg("spacing"), py::arg("voxel"), py::arg("layers"));

    py::class_<TerrainArrays>(m, "TerrainArrays")
        .def(py::init<>())
        .def_readonly("columns", &TerrainArrays::columns)
        .def_readonly("rows", &TerrainArrays::rows)
        .def_readonly("voxels_x", &TerrainArrays::voxels_x)
        .def_readonly("voxels_y", &TerrainArrays::voxels_y)
        .def_readonly("layers", &TerrainArrays::layers)
        .def_readonly("bottom", &TerrainArrays::bottom);

    m.def("build_terrain",
        [](std::uintptr_t heights, int columns, int rows, float spacing, float origin_x, float origin_y, float riser, float voxel, float bottom, std::int64_t layers, float radius, std::uintptr_t points, std::uintptr_t distances, std::uintptr_t stream) {
            return build_terrain(ptr<const float>(heights), columns, rows, spacing, origin_x, origin_y, riser, voxel, bottom, layers, radius, ptr<float>(points), ptr<float>(distances), ptr<void>(stream));
        },
        py::arg("heights"), py::arg("columns"), py::arg("rows"), py::arg("spacing"), py::arg("origin_x"), py::arg("origin_y"), py::arg("riser"),
        py::arg("voxel"), py::arg("bottom"), py::arg("layers"), py::arg("radius"), py::arg("points"), py::arg("distances"), py::arg("stream"));

    py::class_<ContactConfig>(m, "ContactConfig")
        .def(py::init<>())
        .def_readwrite("stiffness", &ContactConfig::stiffness)
        .def_readwrite("damping", &ContactConfig::damping)
        .def_readwrite("slip_velocity", &ContactConfig::slip_velocity)
        .def_readwrite("epsilon", &ContactConfig::epsilon)
        .def_readwrite("body_collisions", &ContactConfig::body_collisions)
        .def_readwrite("joint_friction", &ContactConfig::joint_friction);

    m.def("step",
        [](int world_count, std::uintptr_t models, std::uintptr_t params, std::uintptr_t spheres, std::uintptr_t sphere_count, std::uintptr_t free_q_start, std::uintptr_t free_qd_start, std::uintptr_t leg_q, std::uintptr_t leg_qd,
           std::uintptr_t joint_q, std::uintptr_t joint_qd, std::uintptr_t joint_f, std::uintptr_t joint_target_q, std::uintptr_t joint_target_qd,
           std::uintptr_t joint_target_ke, std::uintptr_t joint_target_kd, std::uintptr_t active, std::uintptr_t joint_q_out, std::uintptr_t joint_qd_out,
           std::uintptr_t contact_f, std::uintptr_t rigid_contact_normal, std::uintptr_t finite, float h, int substeps,
           const TerrainArrays& terrain, const ContactConfig& contact, std::uintptr_t stream, int uniform_model,
           std::uintptr_t seg_body, std::uintptr_t seg_com, std::uintptr_t body_f) {
            StepArrays io{};
            io.world_count = world_count;
            io.models = ptr<const void>(models);
            io.params = ptr<const float>(params);
            io.spheres = ptr<const float>(spheres);
            io.sphere_count = ptr<const int>(sphere_count);
            io.free_q_start = ptr<const int>(free_q_start);
            io.free_qd_start = ptr<const int>(free_qd_start);
            io.leg_q = ptr<const int>(leg_q);
            io.leg_qd = ptr<const int>(leg_qd);
            io.seg_body = ptr<const int>(seg_body);
            io.seg_com = ptr<const float>(seg_com);
            io.body_f = ptr<const float>(body_f);
            io.joint_q = ptr<const float>(joint_q);
            io.joint_qd = ptr<const float>(joint_qd);
            io.joint_f = ptr<const float>(joint_f);
            io.joint_target_q = ptr<const float>(joint_target_q);
            io.joint_target_qd = ptr<const float>(joint_target_qd);
            io.joint_target_ke = ptr<const float>(joint_target_ke);
            io.joint_target_kd = ptr<const float>(joint_target_kd);
            io.active = ptr<const std::uint8_t>(active);
            io.joint_q_out = ptr<float>(joint_q_out);
            io.joint_qd_out = ptr<float>(joint_qd_out);
            io.contact_f = ptr<float>(contact_f);
            io.rigid_contact_normal = ptr<float>(rigid_contact_normal);
            io.finite = ptr<std::uint8_t>(finite);
            io.h = h;
            io.substeps = substeps;
            io.uniform_model = uniform_model;
            step(io, terrain, contact, ptr<void>(stream));
        },
        py::arg("world_count"), py::arg("models"), py::arg("params"), py::arg("spheres"), py::arg("sphere_count"), py::arg("free_q_start"), py::arg("free_qd_start"), py::arg("leg_q"), py::arg("leg_qd"),
        py::arg("joint_q"), py::arg("joint_qd"), py::arg("joint_f"), py::arg("joint_target_q"), py::arg("joint_target_qd"), py::arg("joint_target_ke"), py::arg("joint_target_kd"),
        py::arg("active"), py::arg("joint_q_out"), py::arg("joint_qd_out"), py::arg("contact_f"), py::arg("rigid_contact_normal"), py::arg("finite"),
        py::arg("h"), py::arg("substeps"), py::arg("terrain"), py::arg("contact"), py::arg("stream"), py::arg("uniform_model") = 0,
        py::arg("seg_body") = 0, py::arg("seg_com") = 0, py::arg("body_f") = 0);

    const auto diff_arrays = [](int batch, std::uintptr_t models, std::uintptr_t params, std::uintptr_t spheres, std::uintptr_t sphere_count, std::uintptr_t world,
                                std::uintptr_t x, std::uintptr_t tau, std::uintptr_t x_out, std::uintptr_t x_out_gradient, std::uintptr_t x_gradient, std::uintptr_t tau_gradient, float h, int substeps) {
        DiffArrays io{};
        io.batch = batch;
        io.models = ptr<const void>(models);
        io.params = ptr<const float>(params);
        io.spheres = ptr<const float>(spheres);
        io.sphere_count = ptr<const int>(sphere_count);
        io.world = ptr<const int>(world);
        io.x = ptr<const float>(x);
        io.tau = ptr<const float>(tau);
        io.x_out = ptr<float>(x_out);
        io.x_out_gradient = ptr<const float>(x_out_gradient);
        io.x_gradient = ptr<float>(x_gradient);
        io.tau_gradient = ptr<float>(tau_gradient);
        io.h = h;
        io.substeps = substeps;
        return io;
    };
    m.attr("MAX_DIFF_SUBSTEPS") = MAX_DIFF_SUBSTEPS;
    m.def("diff_step",
        [diff_arrays](int batch, std::uintptr_t models, std::uintptr_t params, std::uintptr_t spheres, std::uintptr_t sphere_count, std::uintptr_t world,
           std::uintptr_t x, std::uintptr_t tau, std::uintptr_t x_out, float h, int substeps, const TerrainArrays& terrain, const ContactConfig& contact, std::uintptr_t stream,
           std::uintptr_t foot_force_out, std::uintptr_t foot_normal_out) {
            DiffArrays io = diff_arrays(batch, models, params, spheres, sphere_count, world, x, tau, x_out, 0, 0, 0, h, substeps);
            io.foot_force_out = ptr<float>(foot_force_out);
            io.foot_normal_out = ptr<float>(foot_normal_out);
            diff_step(io, terrain, contact, ptr<void>(stream));
        },
        py::arg("batch"), py::arg("models"), py::arg("params"), py::arg("spheres"), py::arg("sphere_count"), py::arg("world"), py::arg("x"), py::arg("tau"), py::arg("x_out"),
        py::arg("h"), py::arg("substeps"), py::arg("terrain"), py::arg("contact"), py::arg("stream"), py::arg("foot_force_out") = 0, py::arg("foot_normal_out") = 0);
    m.def("diff_step_backward",
        [diff_arrays](int batch, std::uintptr_t models, std::uintptr_t params, std::uintptr_t spheres, std::uintptr_t sphere_count, std::uintptr_t world,
           std::uintptr_t x, std::uintptr_t tau, std::uintptr_t x_out_gradient, std::uintptr_t x_gradient, std::uintptr_t tau_gradient, float h, int substeps,
           const TerrainArrays& terrain, const ContactConfig& contact, std::uintptr_t stream, std::uintptr_t foot_force_gradient) {
            DiffArrays io = diff_arrays(batch, models, params, spheres, sphere_count, world, x, tau, 0, x_out_gradient, x_gradient, tau_gradient, h, substeps);
            io.foot_force_gradient = ptr<const float>(foot_force_gradient);
            diff_step_backward(io, terrain, contact, ptr<void>(stream));
        },
        py::arg("batch"), py::arg("models"), py::arg("params"), py::arg("spheres"), py::arg("sphere_count"), py::arg("world"), py::arg("x"), py::arg("tau"),
        py::arg("x_out_gradient"), py::arg("x_gradient"), py::arg("tau_gradient"), py::arg("h"), py::arg("substeps"), py::arg("terrain"), py::arg("contact"), py::arg("stream"),
        py::arg("foot_force_gradient") = 0);
}
