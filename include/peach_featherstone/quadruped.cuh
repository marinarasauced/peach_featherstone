// =================================================================================================
// quadruped.cuh
//
// Date : 2026-11-19
// Created by : Marina NELSON
//
// This file includes the quadruped model, its state, bodies, legs, feet, collision spheres, 
// applied wrenches, mass matrix, the adjoint of the dynamics, and the generated robot models.
//
// =================================================================================================

#pragma once

#include "peach_featherstone/quadruped/adjoint.cuh"
#include "peach_featherstone/quadruped/bodies.cuh"
#include "peach_featherstone/quadruped/foot.cuh"
#include "peach_featherstone/quadruped/leg.cuh"
#include "peach_featherstone/quadruped/mass.cuh"
#include "peach_featherstone/quadruped/model.cuh"
#include "peach_featherstone/quadruped/segment.cuh"
#include "peach_featherstone/quadruped/sphere.cuh"
#include "peach_featherstone/quadruped/wrench.cuh"
#include "peach_featherstone/quadruped/state.cuh"
