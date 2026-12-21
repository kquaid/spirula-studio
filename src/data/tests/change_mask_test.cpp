#include "app/ChangeMask.h"

#include "core/CameraModel.h"

#include <cmath>
#include <cstdio>

using namespace spirula;

namespace {
int failures = 0;

void check(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", message); ++failures; }
}

// One 100x100 pinhole camera at the origin looking down +Z, 10x10 cells of 10 px.
PostSplitCameras camera() {
    PostSplitCameras post;
    post.n_post = 1;
    post.viewmats = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    post.intrins = {100, 100, 50, 50};
    post.post_widths = {100};
    post.post_heights = {100};
    post.post_models = {(int32_t)CameraModelType::PINHOLE};
    return post;
}

SplatGeometry splat(float x, float y, float z, float log_scale) {
    SplatGeometry g;
    g.n = 1;
    g.means = {x, y, z};
    g.quats = {1, 0, 0, 0};
    g.scales = {log_scale, log_scale, log_scale};
    return g;
}

std::vector<uint8_t> cells_with(int x, int y) {
    std::vector<uint8_t> c(100, 0);
    c[(size_t)y * 10 + x] = 1;
    return c;
}

bool active(const SplatGeometry& g, const std::vector<uint8_t>& cells) {
    const PostSplitCameras post = camera();
    return active_splats(g, post, {make_change_grid(cells, 10, 10)})[0] != 0;
}

void downsample_and_changes() {
    uint8_t rgb[4 * 4 * 3];
    for (int i = 0; i < 4 * 4; i++) rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = (i % 4) < 2 ? 0 : 255;
    const std::vector<float> d = box_downsample(rgb, 4, 4, 2, 2);
    check(d.size() == 12 && d[0] == 0.0f && std::fabs(d[3] - 1.0f) < 1e-6f, "cells average their pixels");

    std::vector<float> a(25 * 3, 0.5f), b = a;
    b[(2 * 5 + 2) * 3 + 1] += 0.1f;
    check(changed_cells(a, a, 5, 5, 0.03f, 0)[12] == 0, "identical images change nothing");
    const auto one = changed_cells(a, b, 5, 5, 0.03f, 0);
    int n = 0;
    for (uint8_t v : one) n += v;
    check(n == 1 && one[12] == 1, "a difference above the threshold marks its cell");
    check(changed_cells(a, b, 5, 5, 0.2f, 0)[12] == 0, "and one below it does not");
    const auto grown = changed_cells(a, b, 5, 5, 0.03f, 1);
    n = 0;
    for (uint8_t v : grown) n += v;
    check(n == 9 && grown[6] == 1 && grown[18] == 1, "dilation grows by a cell in every direction");
}

void rectangles() {
    const ChangeGrid g = make_change_grid(cells_with(5, 5), 10, 10);
    check(grid_touched(g, 5.2f, 5.2f, 5.8f, 5.8f), "a rectangle inside the cell touches it");
    check(grid_touched(g, 4.0f, 4.0f, 5.1f, 5.1f), "one that overlaps the corner touches it");
    check(!grid_touched(g, 6.0f, 5.0f, 8.0f, 6.0f), "a neighbour does not");
    check(!grid_touched(g, -5.0f, -5.0f, -1.0f, -1.0f), "off the grid touches nothing");
    check(!grid_touched(g, 20.0f, 0.0f, 30.0f, 10.0f), "past the edge touches nothing");
}

void projection() {
    // Depth 5, focal 100: the centre pixel (50, 50) is cell (5, 5).
    check(active(splat(0, 0, 5, std::log(0.01f)), cells_with(5, 5)), "a small splat over a changed cell is active");
    check(!active(splat(0, 0, 5, std::log(0.01f)), cells_with(0, 0)), "and not over an unchanged one");
    // x = 1 at depth 5 lands at pixel 70, cell 7.
    check(active(splat(1, 0, 5, std::log(0.01f)), cells_with(7, 5)), "an offset splat lands on the right cell");
    check(!active(splat(1, 0, 5, std::log(0.01f)), cells_with(3, 5)), "not the mirrored one");
    // A radius-0.5 splat at depth 5 spans about 3 sigma * 10 px = 30 px, reaching cell 2.
    check(active(splat(0, 0, 5, std::log(0.5f)), cells_with(2, 5)), "a large splat reaches distant changed cells");
    check(!active(splat(0, 0, -5, std::log(0.5f)), cells_with(5, 5)), "a splat behind the camera is never active");
    check(!active(splat(40, 0, 5, std::log(0.01f)), cells_with(5, 5)), "a splat far outside the view is not active");
}

void overlay() {
    std::vector<uint8_t> rgb(4 * 4 * 3, 0);
    std::vector<uint8_t> raw(4, 0), grown(4, 0);   // 2x2 cells over a 4x4 image
    raw[0] = grown[0] = 1;
    grown[1] = 1;
    draw_change_overlay(rgb, 4, 4, raw, grown, 2, 2);
    check(rgb[0] > 200, "a changed cell is drawn nearly white");
    check(rgb[(0 * 4 + 2) * 3] > 60 && rgb[(0 * 4 + 2) * 3] < 140, "a margin cell is drawn faintly");
    check(rgb[(2 * 4 + 0) * 3] == 0, "other cells are left alone");
}

void support() {
    PostSplitCameras post = camera();
    check(change_mask_supported(post, 1), "one pinhole camera per image is supported");
    check(!change_mask_supported(post, 2), "a camera/image count mismatch is not");
    post.post_models[0] = (int32_t)CameraModelType::FISHEYE;
    check(!change_mask_supported(post, 1), "a fisheye camera is not");
    post = camera();
    post.any_warp = true;
    check(!change_mask_supported(post, 1), "split or warped cameras are not");
}
}  // namespace

int main() {
    downsample_and_changes();
    rectangles();
    overlay();
    projection();
    support();
    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::printf("change_mask_test: ok\n");
    return 0;
}
