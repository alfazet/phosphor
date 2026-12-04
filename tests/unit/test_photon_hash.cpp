#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstddef>
#include <set>

#include "../utils.hpp"
#include "common/photon_hash.h"

using Catch::Approx;

SpatialHashGrid make_grid(f32 ox, f32 oy, f32 oz, f32 cx, f32 cy, f32 cz, u32 res) {
    SpatialHashGrid g{};
    g.origin = f4(ox, oy, oz);
    g.cell_sizes = f4(cx, cy, cz);
    g.grid_res = res;
    return g;
}

float4 cell_center(const SpatialHashGrid &g, u32 x, u32 y, u32 z) {
    return f4(g.origin.x + ((f32)x + 0.5f) * g.cell_sizes.x, g.origin.y + ((f32)y + 0.5f) * g.cell_sizes.y,
              g.origin.z + ((f32)z + 0.5f) * g.cell_sizes.z);
}

TEST_CASE("SpatialHashGrid layout is stable", "[photon_hash][layout]") {
    STATIC_REQUIRE(sizeof(SpatialHashGrid) == 48);
    STATIC_REQUIRE(alignof(SpatialHashGrid) % 16 == 0);
    STATIC_REQUIRE(offsetof(SpatialHashGrid, origin) == 0);
    STATIC_REQUIRE(offsetof(SpatialHashGrid, cell_sizes) == 16);
    STATIC_REQUIRE(offsetof(SpatialHashGrid, grid_res) == 32);
}

TEST_CASE("hash packing is pinned", "[photon_hash]") {
    const SpatialHashGrid g = make_grid(0, 0, 0, 1, 1, 1, 4);

    CHECK(cell_index_for_pos(f4(0.5f, 0.5f, 0.5f), g) == 1u);  // (0,0,0)
    CHECK(cell_index_for_pos(f4(0.5f, 0.5f, 1.5f), g) == 2u);  // (0,0,1), z fastest
    CHECK(cell_index_for_pos(f4(0.5f, 1.5f, 0.5f), g) == 5u);  // (0,1,0), y stride 4
    CHECK(cell_index_for_pos(f4(1.5f, 0.5f, 0.5f), g) == 17u); // (1,0,0), x stride 16
    CHECK(cell_index_for_pos(f4(3.5f, 3.5f, 3.5f), g) == 64u); // (3,3,3) = grid_res^3
}

TEST_CASE("origin and per-axis cell sizes are applied", "[photon_hash]") {
    const SpatialHashGrid offset = make_grid(-10, -20, -30, 2, 2, 2, 4);

    CHECK(cell_index_for_pos(f4(-9.5f, -19.5f, -29.5f), offset) == 1u);  // (0,0,0)
    CHECK(cell_index_for_pos(f4(-7.5f, -19.5f, -29.5f), offset) == 17u); // (1,0,0)
    CHECK(cell_index_for_pos(f4(-9.5f, -17.5f, -29.5f), offset) == 5u);  // (0,1,0)
    CHECK(cell_index_for_pos(f4(-9.5f, -19.5f, -27.5f), offset) == 2u);  // (0,0,1)

    const SpatialHashGrid stretched = make_grid(0, 0, 0, 1, 2, 4, 8);

    CHECK(cell_index_for_pos(f4(1.5f, 0.5f, 0.5f), stretched) == 65u);    // (1,0,0)
    CHECK(cell_index_for_pos(f4(0.5f, 3.0f, 0.5f), stretched) == 9u);     // (0,1,0)
    CHECK(cell_index_for_pos(f4(0.5f, 0.5f, 6.0f), stretched) == 2u);     // (0,0,1)
    CHECK(cell_index_for_pos(f4(4.5f, 10.0f, 14.0f), stretched) == 300u); // (4,5,3)
}

TEST_CASE("positions outside the grid hash to INVALID_GRID_CELL", "[photon_hash]") {
    const SpatialHashGrid g = make_grid(0, 0, 0, 1, 1, 1, 4);

    CHECK(cell_index_for_pos(f4(-0.001f, 0.5f, 0.5f), g) == INVALID_GRID_CELL);
    CHECK(cell_index_for_pos(f4(0.5f, -0.001f, 0.5f), g) == INVALID_GRID_CELL);
    CHECK(cell_index_for_pos(f4(0.5f, 0.5f, -0.001f), g) == INVALID_GRID_CELL);
    CHECK(cell_index_for_pos(f4(4.0f, 0.5f, 0.5f), g) == INVALID_GRID_CELL);
    CHECK(cell_index_for_pos(f4(100.0f, 0.5f, 0.5f), g) == INVALID_GRID_CELL);
    CHECK(cell_index_for_pos(f4(-0.0f, -0.0f, -0.0f), g) == 1u);
}

TEST_CASE("cells map one-to-one onto [1, grid_res^3]", "[photon_hash]") {
    const auto res = GENERATE(1u, 2u, 4u, 16u);
    CAPTURE(res);

    const SpatialHashGrid g = make_grid(0, 0, 0, 1, 1, 1, res);

    std::set<u32> seen;
    for (u32 x = 0; x < res; x++)
        for (u32 y = 0; y < res; y++)
            for (u32 z = 0; z < res; z++)
                seen.insert(cell_index_for_pos(cell_center(g, x, y, z), g));

    CHECK(seen.size() == (size_t)res * res * res);
    CHECK(seen.count(INVALID_GRID_CELL) == 0);
    CHECK(*seen.begin() == 1u);
    CHECK(*seen.rbegin() == (u32)res * res * res);
}

TEST_CASE("27 neighbouring positions hash to 27 distinct cells", "[photon_hash]") {
    const SpatialHashGrid unit = make_grid(0, 0, 0, 1, 1, 1, 8);
    const SpatialHashGrid scaled = make_grid(-4, -4, -4, 0.25f, 0.5f, 1.0f, 64);

    for (const SpatialHashGrid &g : {unit, scaled}) {
        const u32 mid = g.grid_res / 2;
        const float4 p = cell_center(g, mid, mid, mid);

        std::set<u32> seen;
        for (i32 dz = -1; dz <= 1; dz++)
            for (i32 dy = -1; dy <= 1; dy++)
                for (i32 dx = -1; dx <= 1; dx++) {
                    float4 q = p;
                    q.x += (f32)dx * g.cell_sizes.x;
                    q.y += (f32)dy * g.cell_sizes.y;
                    q.z += (f32)dz * g.cell_sizes.z;

                    const u32 h = cell_index_for_pos(q, g);
                    CHECK(h != INVALID_GRID_CELL);
                    seen.insert(h);
                }

        CHECK(seen.size() == 27);
    }
}

TEST_CASE("build_spatial_hash_grid derives the grid from the bbox", "[photon_hash]") {
    const BoundingBox bbox = make_bbox(-1, -2, -3, 3, 2, 5);
    const SpatialHashGrid g = build_spatial_hash_grid(bbox, 4);

    CHECK(g.grid_res == 4u);
    CHECK(g.origin.x == Approx(-1.0f));
    CHECK(g.origin.y == Approx(-2.0f));
    CHECK(g.origin.z == Approx(-3.0f));
    CHECK(g.cell_sizes.x == Approx(1.0f));
    CHECK(g.cell_sizes.y == Approx(1.0f));
    CHECK(g.cell_sizes.z == Approx(2.0f));
}

TEST_CASE("degenerate axes clamp to MIN_CELL_SIZE", "[photon_hash]") {
    const SpatialHashGrid slab = build_spatial_hash_grid(make_bbox(0, 0, 0, 1, 0, 1), 16);
    CHECK(slab.cell_sizes.y == Approx(MIN_CELL_SIZE));
    CHECK(slab.cell_sizes.x > MIN_CELL_SIZE);

    const SpatialHashGrid point = build_spatial_hash_grid(make_bbox(5, 5, 5, 5, 5, 5), 16);
    CHECK(point.cell_sizes.x == Approx(MIN_CELL_SIZE));
    CHECK(point.cell_sizes.y == Approx(MIN_CELL_SIZE));
    CHECK(point.cell_sizes.z == Approx(MIN_CELL_SIZE));
    CHECK(cell_index_for_pos(f4(5, 5, 5), point) == 1u);
}
