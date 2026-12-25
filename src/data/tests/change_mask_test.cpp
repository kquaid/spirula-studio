#include "app/ChangeMask.h"

#include "core/CameraModel.h"

#include <algorithm>
#include <cstdio>

using namespace spirula;

namespace {
int failures = 0;

void check(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", message); ++failures; }
}

// One 100x100 pinhole camera at the origin looking down +Z.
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

SplatGeometry splats(std::initializer_list<float> xs, float log_scale) {
    SplatGeometry g;
    for (float x : xs) {
        g.n++;
        g.means.insert(g.means.end(), {x, 0.0f, 10.0f});
        g.quats.insert(g.quats.end(), {1, 0, 0, 0});
        g.scales.insert(g.scales.end(), {log_scale, log_scale, log_scale});
        g.opacities.push_back(0.0f);
    }
    return g;
}

void errors() {
    std::vector<float> a(100 * 100 * 3, 0.5f), b = a;
    const std::vector<uint8_t> none = error_mask(a.data(), b.data(), 100, 100, 3, 0.05f, false);
    check(std::count(none.begin(), none.end(), 1) == 0, "equal images have no wrong pixels");
    for (int c = 0; c < 3; c++) b[((size_t)20 * 100 + 30) * 3 + c] = 0.9f;
    const std::vector<uint8_t> m = error_mask(a.data(), b.data(), 100, 100, 3, 0.05f, false);
    check(m[(size_t)20 * 100 + 30] == 1 && std::count(m.begin(), m.end(), 1) == 1, "one pixel is wrong");
    b[((size_t)40 * 100 + 40) * 3] = 0.52f;
    check(error_mask(a.data(), b.data(), 100, 100, 3, 0.05f, false)[(size_t)40 * 100 + 40] == 0,
          "a small difference stays below the threshold");
    b[((size_t)50 * 100 + 50) * 3] = NAN;
    check(error_mask(a.data(), b.data(), 100, 100, 3, 0.05f, false)[(size_t)50 * 100 + 50] == 1,
          "a non-finite pixel is wrong");
}

void growing() {
    std::vector<uint8_t> m(100 * 100, 0);
    m[(size_t)50 * 100 + 50] = 1;
    const std::vector<uint8_t> g = grow_mask(m, 100, 100, 3);
    check(std::count(g.begin(), g.end(), 1) == 49, "a margin of 3 grows one pixel to 7x7");
    check(g[(size_t)47 * 100 + 47] == 1 && g[(size_t)46 * 100 + 50] == 0, "the growth is a square");
    check(grow_mask(m, 100, 100, 0) == m, "no margin leaves the mask");
}

void picking() {
    const PostSplitCameras post = camera();
    ChangeMaskSettings s;
    s.margin_px = 0;
    ChangeMask mask(post, s);
    // Splats at x = -5 and +5 project to u = 50 -/+ 50 px... use a small one near each side.
    mask.begin(splats({-4.0f, 0.0f, 4.0f}, -3.0f));
    std::vector<float> render(100 * 100 * 3, 0.5f), gt = render;
    for (int y = 48; y < 52; y++)
        for (int x = 48; x < 52; x++)
            for (int c = 0; c < 3; c++) gt[((size_t)y * 100 + x) * 3 + c] = 1.0f;
    const int64_t wrong = mask.add_camera(0, render.data(), gt.data(), 100, 100, 3, false);
    check(wrong == 16, "the wrong pixels are counted");
    check(mask.active()[1] == 1, "the splat on the error is active");
    check(mask.active()[0] == 0 && mask.active()[2] == 0, "splats away from it stay frozen");
}

void margins() {
    const PostSplitCameras post = camera();
    ChangeMaskSettings s;
    s.margin_px = 25;
    ChangeMask mask(post, s);
    mask.begin(splats({1.0f}, -3.0f));   // lands near u = 60
    std::vector<float> render(100 * 100 * 3, 0.5f), gt = render;
    for (int c = 0; c < 3; c++) gt[((size_t)50 * 100 + 40) * 3 + c] = 1.0f;
    mask.add_camera(0, render.data(), gt.data(), 100, 100, 3, false);
    check(mask.active()[0] == 1, "the margin reaches splats beside the error");
}
void previews() {
    const PostSplitCameras post = camera();
    ChangeMask mask(post, {});
    mask.begin(splats({0.0f}, -3.0f));
    std::vector<float> render(100 * 100 * 3, 0.5f);
    mask.add_camera(0, render.data(), render.data(), 100, 100, 3, false);
    std::vector<uint8_t> rgb;
    int w = 0, h = 0;
    check(!mask.preview(1, "missing.png", rgb, w, h), "no extra preview unless one was chosen");
    check(!mask.preview(2, "missing.png", rgb, w, h), "only two preview slots");
}
}  // namespace

int main() {
    previews();
    errors();
    growing();
    picking();
    margins();
    check(change_mask_supported(camera(), 1) && !change_mask_supported(camera(), 2), "support check");
    if (failures == 0) std::puts("change_mask_test: ok");
    return failures ? 1 : 0;
}
