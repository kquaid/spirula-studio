#include "app/ChangeMask.h"

#include "core/CameraModel.h"
#include "external/stb_image.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>

namespace spirula {

std::vector<float> box_downsample(const uint8_t* rgb, int w, int h, int gw, int gh) {
    std::vector<float> out((size_t)gw * gh * 3, 0.0f);
    for (int gy = 0; gy < gh; gy++) {
        const int y0 = (int)((int64_t)gy * h / gh);
        const int y1 = std::max(y0 + 1, (int)((int64_t)(gy + 1) * h / gh));
        for (int gx = 0; gx < gw; gx++) {
            const int x0 = (int)((int64_t)gx * w / gw);
            const int x1 = std::max(x0 + 1, (int)((int64_t)(gx + 1) * w / gw));
            double sum[3] = {0, 0, 0};
            for (int y = y0; y < y1 && y < h; y++)
                for (int x = x0; x < x1 && x < w; x++)
                    for (int c = 0; c < 3; c++) sum[c] += rgb[((size_t)y * w + x) * 3 + c];
            const double n = (double)(std::min(y1, h) - y0) * (std::min(x1, w) - x0);
            for (int c = 0; c < 3; c++)
                out[((size_t)gy * gw + gx) * 3 + c] = n > 0 ? (float)(sum[c] / n / 255.0) : 0.0f;
        }
    }
    return out;
}

std::vector<uint8_t> changed_cells(const std::vector<float>& a, const std::vector<float>& b,
                                   int gw, int gh, float threshold, int dilate) {
    std::vector<uint8_t> hit((size_t)gw * gh, 0);
    for (size_t i = 0; i < hit.size(); i++) {
        float d = 0;
        for (int c = 0; c < 3; c++) d = std::max(d, std::fabs(a[i * 3 + c] - b[i * 3 + c]));
        hit[i] = d > threshold ? 1 : 0;
    }
    if (dilate <= 0) return hit;

    // Separable max filter: rows, then columns.
    std::vector<uint8_t> rows(hit.size(), 0), out(hit.size(), 0);
    for (int y = 0; y < gh; y++)
        for (int x = 0; x < gw; x++) {
            uint8_t v = 0;
            for (int k = std::max(0, x - dilate); k <= std::min(gw - 1, x + dilate) && !v; k++)
                v = hit[(size_t)y * gw + k];
            rows[(size_t)y * gw + x] = v;
        }
    for (int y = 0; y < gh; y++)
        for (int x = 0; x < gw; x++) {
            uint8_t v = 0;
            for (int k = std::max(0, y - dilate); k <= std::min(gh - 1, y + dilate) && !v; k++)
                v = rows[(size_t)k * gw + x];
            out[(size_t)y * gw + x] = v;
        }
    return out;
}

void draw_change_overlay(std::vector<uint8_t>& rgb, int w, int h, const std::vector<uint8_t>& raw,
                         const std::vector<uint8_t>& grown, int gw, int gh) {
    for (int y = 0; y < h; y++) {
        const size_t cy = (size_t)std::min(gh - 1, (int)((int64_t)y * gh / h));
        for (int x = 0; x < w; x++) {
            const size_t cell = cy * gw + (size_t)std::min(gw - 1, (int)((int64_t)x * gw / w));
            const int mix = raw[cell] ? 217 : grown[cell] ? 102 : 0;   // of 255
            if (!mix) continue;
            uint8_t* px = &rgb[((size_t)y * w + x) * 3];
            for (int c = 0; c < 3; c++) px[c] = (uint8_t)((px[c] * (255 - mix) + 255 * mix) / 255);
        }
    }
}

ChangeGrid make_change_grid(const std::vector<uint8_t>& cells, int w, int h) {
    ChangeGrid g;
    g.w = w;
    g.h = h;
    g.integral.assign((size_t)(w + 1) * (h + 1), 0u);
    for (int y = 0; y < h; y++) {
        uint32_t row = 0;
        for (int x = 0; x < w; x++) {
            row += cells[(size_t)y * w + x];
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

std::vector<uint8_t> active_splats(const SplatGeometry& geo, const PostSplitCameras& post,
                                   const std::vector<ChangeGrid>& grids) {
    const int64_t n = geo.n;
    const size_t cams = (size_t)post.n_post;
    std::vector<uint8_t> active((size_t)n, 0);

#pragma omp parallel for schedule(static)
    for (long long s = 0; s < (long long)n; s++) {
        const float* p = &geo.means[(size_t)s * 3];
        const float* q = &geo.quats[(size_t)s * 4];
        const float* sc = &geo.scales[(size_t)s * 3];
        if (!std::isfinite(p[0] + p[1] + p[2] + sc[0] + sc[1] + sc[2])) continue;

        // M = R * diag(exp(scale)); covariance = M * M^T.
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
        float cov[9];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                cov[r * 3 + c] = M[r * 3] * M[c * 3] + M[r * 3 + 1] * M[c * 3 + 1] +
                                 M[r * 3 + 2] * M[c * 3 + 2];

        for (size_t c = 0; c < cams; c++) {
            const float* V = &post.viewmats[c * 16];
            const float x = V[0] * p[0] + V[1] * p[1] + V[2] * p[2] + V[3];
            const float y = V[4] * p[0] + V[5] * p[1] + V[6] * p[2] + V[7];
            const float z = V[8] * p[0] + V[9] * p[1] + V[10] * p[2] + V[11];
            if (!(z > 0.01f)) continue;
            const float fx = post.intrins[c * 4], fy = post.intrins[c * 4 + 1];
            const float cx = post.intrins[c * 4 + 2], cy = post.intrins[c * 4 + 3];

            // Camera-space covariance (Vr * cov * Vr^T), then the pinhole Jacobian.
            float t[9], cc[9];
            for (int r = 0; r < 3; r++)
                for (int k = 0; k < 3; k++)
                    t[r * 3 + k] = V[r * 4] * cov[k] + V[r * 4 + 1] * cov[3 + k] + V[r * 4 + 2] * cov[6 + k];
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

            const float u = fx * x * iz + cx, v = fy * y * iz + cy;
            const float scale = (float)grids[c].w / (float)post.post_widths[c];
            const float rc = rad * scale, uc = u * scale, vc = v * scale;
            if (grid_touched(grids[c], uc - rc, vc - rc, uc + rc, vc + rc)) {
                active[(size_t)s] = 1;
                break;
            }
        }
    }
    return active;
}

ChangeMask::ChangeMask(const PostSplitCameras& post, const ChangeMaskSettings& settings)
    : _post(post), _s(settings) {
    const size_t cams = (size_t)post.n_post;
    _gw.resize(cams);
    _gh.resize(cams);
    for (size_t c = 0; c < cams; c++) {
        _gw[c] = std::max(1, (post.post_widths[c] + _s.cell_px - 1) / _s.cell_px);
        _gh[c] = std::max(1, (post.post_heights[c] + _s.cell_px - 1) / _s.cell_px);
    }
}

std::vector<std::vector<float>> ChangeMask::load(const std::vector<std::string>& paths) const {
    const size_t cams = paths.size();
    std::vector<std::vector<float>> out(cams);
    std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic)
    for (long long c = 0; c < (long long)cams; c++) {
        try {
            int w = 0, h = 0, channels = 0;
            stbi_uc* px = stbi_load(paths[(size_t)c].c_str(), &w, &h, &channels, 3);
            if (!px) throw std::runtime_error("image could not be read: " + paths[(size_t)c]);
            out[(size_t)c] = box_downsample(px, w, h, _gw[(size_t)c], _gh[(size_t)c]);
            stbi_image_free(px);
        } catch (...) {
#pragma omp critical(change_mask_load)
            if (!failure) failure = std::current_exception();
        }
    }
    if (failure) std::rethrow_exception(failure);
    return out;
}

void ChangeMask::observe(const std::vector<std::string>& image_paths) {
    _prev = load(image_paths);
}

std::vector<uint8_t> ChangeMask::update(const std::vector<std::string>& image_paths,
                                        const SplatGeometry& geo, int64_t* changed) {
    std::vector<std::vector<float>> now = load(image_paths);
    if (_prev.size() != now.size()) {
        _prev = std::move(now);
        return std::vector<uint8_t>((size_t)geo.n, 1);
    }
    std::vector<ChangeGrid> grids(now.size());
    int64_t total = 0;
    for (size_t c = 0; c < now.size(); c++) {
        const std::vector<uint8_t> cells =
            changed_cells(_prev[c], now[c], _gw[c], _gh[c], _s.threshold, _s.dilate_cells);
        if (c == 0) {
            _raw0 = changed_cells(_prev[c], now[c], _gw[c], _gh[c], _s.threshold, 0);
            _grown0 = cells;
        }
        for (uint8_t v : cells) total += v;
        grids[c] = make_change_grid(cells, _gw[c], _gh[c]);
    }
    _prev = std::move(now);
    if (changed) *changed = total;
    return active_splats(geo, _post, grids);
}

bool ChangeMask::preview(const std::string& image_path, std::vector<uint8_t>& rgb, int& w,
                         int& h) const {
    if (_raw0.empty() || _gw.empty()) return false;
    int channels = 0;
    stbi_uc* px = stbi_load(image_path.c_str(), &w, &h, &channels, 3);
    if (!px) return false;
    rgb.assign(px, px + (size_t)w * h * 3);
    stbi_image_free(px);
    draw_change_overlay(rgb, w, h, _raw0, _grown0, _gw[0], _gh[0]);
    return true;
}

}  // namespace spirula
