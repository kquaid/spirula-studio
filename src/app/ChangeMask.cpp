#include "app/ChangeMask.h"

#include "core/CameraModel.h"
#include "external/stb_image.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace spirula {

namespace {

float srgb_encode(float v) {
    v = std::clamp(v, 0.0f, 1.0f);
    return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
}

}  // namespace

std::vector<uint8_t> error_mask(const float* render, const float* gt, int w, int h, int channels,
                                float threshold, bool linear) {
    std::vector<uint8_t> out((size_t)w * h, 0);
    const int c = std::min(channels, 3);
    std::array<float, 1025> lut{};
    if (linear)
        for (size_t i = 0; i < lut.size(); i++) lut[i] = srgb_encode((float)i / 1024.0f);
    for (size_t p = 0; p < out.size(); p++) {
        float d = 0.0f;
        bool bad = false;
        for (int k = 0; k < c; k++) {
            float r = render[p * channels + k];
            const float g = gt[p * channels + k];
            if (!std::isfinite(r) || !std::isfinite(g)) { bad = true; break; }
            if (linear) r = lut[(size_t)(std::clamp(r, 0.0f, 1.0f) * 1024.0f + 0.5f)];
            d += std::fabs(r - g);
        }
        out[p] = (bad || d / (float)std::max(c, 1) > threshold) ? 1 : 0;
    }
    return out;
}

ChangeGrid make_change_grid(const std::vector<uint8_t>& mask, int w, int h) {
    ChangeGrid g;
    g.w = w;
    g.h = h;
    g.integral.assign((size_t)(w + 1) * (h + 1), 0u);
    for (int y = 0; y < h; y++) {
        uint32_t row = 0;
        for (int x = 0; x < w; x++) {
            row += mask[(size_t)y * w + x];
            g.integral[(size_t)(y + 1) * (w + 1) + (x + 1)] =
                g.integral[(size_t)y * (w + 1) + (x + 1)] + row;
        }
    }
    return g;
}

bool grid_touched(const ChangeGrid& g, float u0, float v0, float u1, float v1) {
    const int x0 = std::clamp((int)std::floor(u0), 0, g.w);
    const int x1 = std::clamp((int)std::ceil(u1), 0, g.w);
    const int y0 = std::clamp((int)std::floor(v0), 0, g.h);
    const int y1 = std::clamp((int)std::ceil(v1), 0, g.h);
    if (x1 <= x0 || y1 <= y0) return false;
    auto at = [&](int y, int x) { return g.integral[(size_t)y * (g.w + 1) + x]; };
    return at(y1, x1) + at(y0, x0) > at(y0, x1) + at(y1, x0);
}

std::vector<uint8_t> grow_mask(const std::vector<uint8_t>& mask, int w, int h, int margin) {
    if (margin <= 0) return mask;
    const ChangeGrid g = make_change_grid(mask, w, h);
    std::vector<uint8_t> out((size_t)w * h, 0);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            out[(size_t)y * w + x] =
                grid_touched(g, (float)(x - margin), (float)(y - margin), (float)(x + margin + 1),
                             (float)(y + margin + 1))
                    ? 1 : 0;
    return out;
}

void draw_change_overlay(std::vector<uint8_t>& rgb, int w, int h, const std::vector<uint8_t>& raw,
                         const std::vector<uint8_t>& grown, int mw, int mh) {
    for (int y = 0; y < h; y++) {
        const size_t my = (size_t)std::min(mh - 1, (int)((int64_t)y * mh / h));
        for (int x = 0; x < w; x++) {
            const size_t i = my * mw + (size_t)std::min(mw - 1, (int)((int64_t)x * mw / w));
            const int mix = raw[i] ? 217 : grown[i] ? 102 : 0;   // of 255
            if (!mix) continue;
            uint8_t* px = &rgb[((size_t)y * w + x) * 3];
            for (int c = 0; c < 3; c++) px[c] = (uint8_t)((px[c] * (255 - mix) + 255 * mix) / 255);
        }
    }
}

bool change_mask_supported(const PostSplitCameras& post, size_t image_count) {
    if (post.any_warp || post.n_post <= 0 || (size_t)post.n_post != image_count) return false;
    const size_t n = (size_t)post.n_post;
    if (post.viewmats.size() < n * 16 || post.intrins.size() < n * 4 ||
        post.post_widths.size() < n || post.post_heights.size() < n || post.post_models.size() < n)
        return false;
    for (size_t i = 0; i < n; i++)
        if (post.post_models[i] != (int32_t)CameraModelType::PINHOLE) return false;
    return true;
}

ChangeMask::ChangeMask(const PostSplitCameras& post, const ChangeMaskSettings& settings)
    : _post(post), _s(settings) {}

void ChangeMask::begin(const SplatGeometry& geo) {
    _n = geo.n;
    _active.assign((size_t)_n, 0);
    _splat.assign((size_t)_n * 9, 0.0f);
    _shots[0] = Shot{};
    _shots[0].cam = 0;
    _shots[1] = Shot{};
#pragma omp parallel for schedule(static)
    for (long long s = 0; s < (long long)_n; s++) {
        const float* p = &geo.means[(size_t)s * 3];
        const float* q = &geo.quats[(size_t)s * 4];
        const float* sc = &geo.scales[(size_t)s * 3];
        float* o = &_splat[(size_t)s * 9];
        if (!std::isfinite(p[0] + p[1] + p[2] + sc[0] + sc[1] + sc[2])) {
            o[0] = o[1] = o[2] = NAN;
            continue;
        }
        float qw = q[0], qx = q[1], qy = q[2], qz = q[3];
        const float qn = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        if (qn > 0 && std::isfinite(qn)) { qw /= qn; qx /= qn; qy /= qn; qz /= qn; }
        else { qw = 1; qx = qy = qz = 0; }
        const float R[9] = {
            1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz),     2 * (qx * qz + qw * qy),
            2 * (qx * qy + qw * qz),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx),
            2 * (qx * qz - qw * qy),     2 * (qy * qz + qw * qx),     1 - 2 * (qx * qx + qy * qy)};
        const float e[3] = {std::exp(sc[0]), std::exp(sc[1]), std::exp(sc[2])};
        float M[9];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) M[r * 3 + c] = R[r * 3 + c] * e[c];
        auto cov = [&](int r, int c) {
            return M[r * 3] * M[c * 3] + M[r * 3 + 1] * M[c * 3 + 1] + M[r * 3 + 2] * M[c * 3 + 2];
        };
        o[0] = p[0]; o[1] = p[1]; o[2] = p[2];
        o[3] = cov(0, 0); o[4] = cov(0, 1); o[5] = cov(0, 2);
        o[6] = cov(1, 1); o[7] = cov(1, 2); o[8] = cov(2, 2);
    }
}

int64_t ChangeMask::add_camera(size_t cam, const float* render, const float* gt, int w, int h,
                               int channels, bool linear) {
    const std::vector<uint8_t> raw = error_mask(render, gt, w, h, channels, _s.threshold, linear);
    int64_t wrong = 0;
    for (uint8_t v : raw) wrong += v;
    const std::vector<uint8_t> grown = grow_mask(raw, w, h, _s.margin_px);
    for (Shot& shot : _shots) {
        if (shot.cam != (int64_t)cam) continue;
        shot.raw = raw;
        shot.grown = grown;
        shot.w = w;
        shot.h = h;
        shot.render.resize((size_t)w * h * 3);
        for (size_t p = 0; p < (size_t)w * h; p++)
            for (int k = 0; k < 3; k++) {
                float v = render[p * channels + std::min(k, channels - 1)];
                v = !std::isfinite(v) ? 0.0f : linear ? srgb_encode(v) : std::clamp(v, 0.0f, 1.0f);
                shot.render[p * 3 + k] = (uint8_t)(v * 255.0f + 0.5f);
            }
    }
    if (wrong == 0) return 0;
    const ChangeGrid grid = make_change_grid(raw, w, h);

    const float* V = &_post.viewmats[cam * 16];
    const float fx = _post.intrins[cam * 4], fy = _post.intrins[cam * 4 + 1];
    const float cx = _post.intrins[cam * 4 + 2], cy = _post.intrins[cam * 4 + 3];
    const float scale = (float)w / (float)_post.post_widths[cam];
    const float margin = (float)_s.margin_px;

#pragma omp parallel for schedule(static)
    for (long long s = 0; s < (long long)_n; s++) {
        if (_active[(size_t)s]) continue;
        const float* o = &_splat[(size_t)s * 9];
        if (!std::isfinite(o[0])) continue;
        const float x = V[0] * o[0] + V[1] * o[1] + V[2] * o[2] + V[3];
        const float y = V[4] * o[0] + V[5] * o[1] + V[6] * o[2] + V[7];
        const float z = V[8] * o[0] + V[9] * o[1] + V[10] * o[2] + V[11];
        if (!(z > 0.01f)) continue;
        const float cv[9] = {o[3], o[4], o[5], o[4], o[6], o[7], o[5], o[7], o[8]};
        float t[9], cc[9];
        for (int r = 0; r < 3; r++)
            for (int k = 0; k < 3; k++)
                t[r * 3 + k] = V[r * 4] * cv[k] + V[r * 4 + 1] * cv[3 + k] + V[r * 4 + 2] * cv[6 + k];
        for (int r = 0; r < 3; r++)
            for (int k = 0; k < 3; k++)
                cc[r * 3 + k] = t[r * 3] * V[k * 4] + t[r * 3 + 1] * V[k * 4 + 1] + t[r * 3 + 2] * V[k * 4 + 2];
        const float iz = 1.0f / z;
        const float J0[3] = {fx * iz, 0, -fx * x * iz * iz};
        const float J1[3] = {0, fy * iz, -fy * y * iz * iz};
        float a = 0.3f, b = 0, d = 0.3f;   // + the rasterizer's low-pass term
        for (int r = 0; r < 3; r++)
            for (int k = 0; k < 3; k++) {
                a += J0[r] * cc[r * 3 + k] * J0[k];
                b += J0[r] * cc[r * 3 + k] * J1[k];
                d += J1[r] * cc[r * 3 + k] * J1[k];
            }
        const float mid = 0.5f * (a + d);
        const float lam = mid + std::sqrt(std::max(0.0f, mid * mid - (a * d - b * b)));
        const float rad = 3.0f * std::sqrt(std::max(lam, 0.0f));
        if (!std::isfinite(rad)) continue;
        const float u = (fx * x * iz + cx) * scale, v = (fy * y * iz + cy) * scale;
        const float rc = rad * scale + margin;
        if (grid_touched(grid, u - rc, v - rc, u + rc, v + rc)) _active[(size_t)s] = 1;
    }
    return wrong;
}

bool ChangeMask::preview(int slot, const std::string& image_path, std::vector<uint8_t>& rgb,
                         int& w, int& h) const {
    if (slot < 0 || slot > 1) return false;
    const Shot& shot = _shots[slot];
    if (shot.raw.empty()) return false;
    int iw = 0, ih = 0, channels = 0;
    stbi_uc* px = stbi_load(image_path.c_str(), &iw, &ih, &channels, 3);
    if (!px) return false;
    std::vector<uint8_t> marked(px, px + (size_t)iw * ih * 3);
    stbi_image_free(px);
    draw_change_overlay(marked, iw, ih, shot.raw, shot.grown, shot.w, shot.h);

    const int gap = 8;   // black
    w = iw * 2 + gap;
    h = ih;
    rgb.assign((size_t)w * h * 3, 0);
    for (int y = 0; y < ih; y++) {
        uint8_t* row = &rgb[(size_t)y * w * 3];
        const size_t ry = (size_t)((int64_t)y * shot.h / ih);
        for (int x = 0; x < iw; x++) {
            const size_t r = ry * shot.w + (size_t)((int64_t)x * shot.w / iw);
            for (int c = 0; c < 3; c++) row[(size_t)x * 3 + c] = shot.render[r * 3 + c];
        }
        std::copy_n(&marked[(size_t)y * iw * 3], (size_t)iw * 3, row + (size_t)(iw + gap) * 3);
    }
    return true;
}

}  // namespace spirula
