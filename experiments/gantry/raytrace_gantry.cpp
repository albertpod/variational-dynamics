// Multi-threaded C++17 physically-based 3D raytracer for the overhead slung-payload gantry.
// Compile with:
//   clang++ -O3 -std=c++17 -ffast-math -pthread experiments/gantry/raytrace_gantry.cpp -o build/raytrace_gantry
//
// Reads a plain-text trace of MuJoCo 3D states and writes supersampled RGB24 frames.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Vec3 {
    float x, y, z;
    constexpr Vec3() : x(0.f), y(0.f), z(0.f) {}
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    inline Vec3 operator+(const Vec3& b) const { return {x + b.x, y + b.y, z + b.z}; }
    inline Vec3 operator-(const Vec3& b) const { return {x - b.x, y - b.y, z - b.z}; }
    inline Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    inline Vec3 operator*(const Vec3& b) const { return {x * b.x, y * b.y, z * b.z}; }
    inline Vec3 operator/(float s) const { float inv = 1.f / s; return {x * inv, y * inv, z * inv}; }
    inline Vec3 operator-() const { return {-x, -y, -z}; }
};

inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3& v) { return std::sqrt(dot(v, v)); }
inline Vec3 normalize(const Vec3& v) {
    float len2 = dot(v, v);
    if (len2 <= 1e-16f) return {0.f, 0.f, 1.f};
    float inv = 1.f / std::sqrt(len2);
    return {v.x * inv, v.y * inv, v.z * inv};
}
inline Vec3 mix(const Vec3& a, const Vec3& b, float t) { return a * (1.f - t) + b * t; }
inline float smoothstep(float e0, float e1, float x) {
    float t = std::clamp((x - e0) / (e1 - e0), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

struct Material {
    Vec3 albedo;
    float roughness;
    float metallic;
    Vec3 emission;
    float reflectivity;
};

struct Hit {
    float t = 1e30f;
    Vec3 normal{0.f, 0.f, 1.f};
    Material mat{};
    int mat_kind = 0; // 0 = regular, 1 = floor, 2 = payload
};

struct FrameData {
    float cart_x, cart_y, cart_z;
    float pay_x, pay_y, pay_z;
    float tip_err, swing_deg, param_unc;
    int has_drop;
    float drop_x, drop_y, drop_z;
    int drop_just_released;
    float drop_bounce_ring;
    int violated_so_far;
};

struct SceneConfig {
    int width = 960;
    int height = 540;
    int ss = 2; // 2x2 supersampling
    float goal_x = 0.65f;
    float goal_y = 0.45f;
    Vec3 accent{0.11f, 0.45f, 0.86f};
    Vec3 payload_col{0.93f, 0.34f, 0.06f};
    float cam_orbit_deg = 12.0f;
};

// Analytic intersections
inline bool intersect_sphere(const Vec3& ro, const Vec3& rd, const Vec3& c, float r, float& t_out, Vec3& n_out) {
    Vec3 oc = ro - c;
    float b = dot(oc, rd);
    float c_term = dot(oc, oc) - r * r;
    float disc = b * b - c_term;
    if (disc < 0.f) return false;
    float s = std::sqrt(disc);
    float t = -b - s;
    if (t < 1e-4f) t = -b + s;
    if (t < 1e-4f) return false;
    t_out = t;
    n_out = (ro + rd * t - c) / r;
    return true;
}

inline bool intersect_aabb(const Vec3& ro, const Vec3& rd, const Vec3& bmin, const Vec3& bmax, float& t_out, Vec3& n_out) {
    Vec3 inv_d{
        1.f / (std::fabs(rd.x) > 1e-8f ? rd.x : (rd.x >= 0.f ? 1e-8f : -1e-8f)),
        1.f / (std::fabs(rd.y) > 1e-8f ? rd.y : (rd.y >= 0.f ? 1e-8f : -1e-8f)),
        1.f / (std::fabs(rd.z) > 1e-8f ? rd.z : (rd.z >= 0.f ? 1e-8f : -1e-8f))
    };
    Vec3 t0s = (bmin - ro) * inv_d;
    Vec3 t1s = (bmax - ro) * inv_d;
    Vec3 tsmaller{std::min(t0s.x, t1s.x), std::min(t0s.y, t1s.y), std::min(t0s.z, t1s.z)};
    Vec3 tbigger{std::max(t0s.x, t1s.x), std::max(t0s.y, t1s.y), std::max(t0s.z, t1s.z)};
    float tmin = std::max({tsmaller.x, tsmaller.y, tsmaller.z});
    float tmax = std::min({tbigger.x, tbigger.y, tbigger.z});
    if (tmax < std::max(tmin, 1e-4f)) return false;
    float t = tmin > 1e-4f ? tmin : tmax;
    if (t < 1e-4f) return false;
    t_out = t;
    Vec3 p = ro + rd * t;
    Vec3 center = (bmin + bmax) * 0.5f;
    Vec3 half = (bmax - bmin) * 0.5f;
    Vec3 d = (p - center);
    float dx = std::fabs(std::fabs(d.x) - half.x);
    float dy = std::fabs(std::fabs(d.y) - half.y);
    float dz = std::fabs(std::fabs(d.z) - half.z);
    if (dx <= dy && dx <= dz) n_out = {d.x > 0.f ? 1.f : -1.f, 0.f, 0.f};
    else if (dy <= dz) n_out = {0.f, d.y > 0.f ? 1.f : -1.f, 0.f};
    else n_out = {0.f, 0.f, d.z > 0.f ? 1.f : -1.f};
    // Subtle bevel normal blend near edges for machined look!
    Vec3 rel{d.x / (half.x + 1e-5f), d.y / (half.y + 1e-5f), d.z / (half.z + 1e-5f)};
    Vec3 bev{
        std::pow(std::clamp(std::fabs(rel.x), 0.f, 1.f), 14.f) * (rel.x >= 0.f ? 1.f : -1.f),
        std::pow(std::clamp(std::fabs(rel.y), 0.f, 1.f), 14.f) * (rel.y >= 0.f ? 1.f : -1.f),
        std::pow(std::clamp(std::fabs(rel.z), 0.f, 1.f), 14.f) * (rel.z >= 0.f ? 1.f : -1.f)
    };
    if (dot(bev, bev) > 1e-4f) n_out = normalize(n_out * 0.65f + normalize(bev) * 0.35f);
    return true;
}

inline bool intersect_capsule(const Vec3& ro, const Vec3& rd, const Vec3& pa, const Vec3& pb, float r, float& t_out, Vec3& n_out) {
    Vec3 ba = pb - pa;
    Vec3 oa = ro - pa;
    float baba = dot(ba, ba);
    if (baba < 1e-10f) return intersect_sphere(ro, rd, pa, r, t_out, n_out);
    float bard = dot(ba, rd);
    float baoa = dot(ba, oa);
    float rdoa = dot(rd, oa);
    float oaoa = dot(oa, oa);
    float a = baba - bard * bard;
    float b = baba * rdoa - baoa * bard;
    float c = baba * oaoa - baoa * baoa - r * r * baba;
    float h = b * b - a * c;
    if (h >= 0.f && std::fabs(a) > 1e-9f) {
        float t = (-b - std::sqrt(h)) / a;
        float y = baoa + t * bard;
        if (y > 0.f && y < baba && t > 1e-4f) {
            t_out = t;
            Vec3 p = ro + rd * t;
            Vec3 proj = pa + ba * (y / baba);
            n_out = (p - proj) / r;
            return true;
        }
    }
    // Check spherical caps
    float t1 = 1e30f, t2 = 1e30f;
    Vec3 n1, n2;
    bool h1 = intersect_sphere(ro, rd, pa, r, t1, n1);
    bool h2 = intersect_sphere(ro, rd, pb, r, t2, n2);
    if (!h1 && !h2) return false;
    if (h1 && (!h2 || t1 <= t2)) { t_out = t1; n_out = n1; return true; }
    t_out = t2; n_out = n2; return true;
}

inline bool intersect_flat_cylinder_z(const Vec3& ro, const Vec3& rd, float cx, float cy, float z0, float z1, float r, float& t_out, Vec3& n_out) {
    float ox = ro.x - cx, oy = ro.y - cy;
    float a = rd.x * rd.x + rd.y * rd.y;
    float b = ox * rd.x + oy * rd.y;
    float c = ox * ox + oy * oy - r * r;
    float best_t = 1e30f;
    Vec3 best_n{0.f, 0.f, 1.f};
    if (a > 1e-9f) {
        float disc = b * b - a * c;
        if (disc >= 0.f) {
            float t = (-b - std::sqrt(disc)) / a;
            if (t > 1e-4f) {
                float z = ro.z + rd.z * t;
                if (z >= z0 && z <= z1) {
                    best_t = t;
                    best_n = normalize({(ro.x + rd.x * t - cx) / r, (ro.y + rd.y * t - cy) / r, 0.f});
                }
            }
        }
    }
    if (std::fabs(rd.z) > 1e-8f) {
        float t_top = (z1 - ro.z) / rd.z;
        if (t_top > 1e-4f && t_top < best_t) {
            float px = ox + rd.x * t_top, py = oy + rd.y * t_top;
            if (px * px + py * py <= r * r) { best_t = t_top; best_n = {0.f, 0.f, 1.f}; }
        }
        float t_bot = (z0 - ro.z) / rd.z;
        if (t_bot > 1e-4f && t_bot < best_t) {
            float px = ox + rd.x * t_bot, py = oy + rd.y * t_bot;
            if (px * px + py * py <= r * r) { best_t = t_bot; best_n = {0.f, 0.f, -1.f}; }
        }
    }
    if (best_t < 1e29f) { t_out = best_t; n_out = best_n; return true; }
    return false;
}

// Distance helpers for soft shadows & ambient occlusion
inline float sd_box(const Vec3& p, const Vec3& c, const Vec3& half) {
    Vec3 d{std::fabs(p.x - c.x) - half.x, std::fabs(p.y - c.y) - half.y, std::fabs(p.z - c.z) - half.z};
    Vec3 m{std::max(d.x, 0.f), std::max(d.y, 0.f), std::max(d.z, 0.f)};
    return length(m) + std::min(std::max({d.x, d.y, d.z}), 0.f);
}

inline float sd_capsule(const Vec3& p, const Vec3& a, const Vec3& b, float r) {
    Vec3 pa = p - a, ba = b - a;
    float h = std::clamp(dot(pa, ba) / std::max(dot(ba, ba), 1e-8f), 0.f, 1.f);
    return length(pa - ba * h) - r;
}

struct BuiltScene {
    FrameData f;
    SceneConfig cfg;
    std::vector<Vec3> trail;
    Vec3 cable_top;
    Vec3 cable_dir;
};

float scene_occluder_sdf(const Vec3& p, const BuiltScene& sc) {
    float d = 1e10f;
    // 4 Corner pillars + baseplates
    const float px_arr[2] = {-0.96f, 0.96f};
    const float py_arr[2] = {-0.80f, 0.80f};
    for (float px : px_arr) {
        for (float py : py_arr) {
            d = std::min(d, sd_box(p, {px, py, 0.605f}, {0.026f, 0.026f, 0.605f}));
            d = std::min(d, sd_box(p, {px, py, 0.012f}, {0.068f, 0.068f, 0.012f}));
        }
        // Y side beams
        d = std::min(d, sd_box(p, {px, 0.0f, 1.185f}, {0.026f, 0.82f, 0.024f}));
    }
    // Rear X tie beam (y = +0.80, open front workspace!)
    d = std::min(d, sd_box(p, {0.0f, 0.80f, 1.185f}, {0.98f, 0.024f, 0.022f}));
    // Moving X-bridge at cart_y
    float cy = sc.f.cart_y;
    d = std::min(d, sd_box(p, {0.0f, cy - 0.044f, 1.202f}, {0.96f, 0.014f, 0.016f}));
    d = std::min(d, sd_box(p, {0.0f, cy + 0.044f, 1.202f}, {0.96f, 0.014f, 0.016f}));
    d = std::min(d, sd_box(p, {-0.96f, cy, 1.202f}, {0.045f, 0.070f, 0.030f}));
    d = std::min(d, sd_box(p, { 0.96f, cy, 1.202f}, {0.045f, 0.070f, 0.030f}));
    // Carriage & gimbal
    Vec3 cpos{sc.f.cart_x, sc.f.cart_y, sc.f.cart_z + 0.035f};
    d = std::min(d, sd_box(p, cpos, {0.072f, 0.072f, 0.030f}));
    // Cable & payload
    Vec3 ppos{sc.f.pay_x, sc.f.pay_y, sc.f.pay_z};
    d = std::min(d, sd_capsule(p, sc.cable_top, ppos, 0.0055f));
    d = std::min(d, length(p - ppos) - 0.050f);
    if (sc.f.has_drop) {
        Vec3 dpos{sc.f.drop_x, sc.f.drop_y, sc.f.drop_z};
        d = std::min(d, length(p - dpos) - 0.035f);
    }
    return d;
}

float calc_soft_shadow(const Vec3& ro, const Vec3& rd, const BuiltScene& sc, float k = 14.f) {
    float res = 1.0f;
    float t = 0.025f;
    for (int i = 0; i < 18 && t < 2.6f; ++i) {
        float h = scene_occluder_sdf(ro + rd * t, sc);
        if (h < 0.0008f) return 0.06f;
        res = std::min(res, k * h / t);
        t += std::clamp(h, 0.02f, 0.22f);
    }
    return std::clamp(res, 0.06f, 1.0f);
}

float calc_ao(const Vec3& p, const Vec3& n, const BuiltScene& sc) {
    float occ = 0.f;
    float sca = 1.f;
    for (int i = 1; i <= 4; ++i) {
        float hr = 0.022f * float(i);
        float d = std::min(p.z, scene_occluder_sdf(p + n * hr, sc));
        occ += (hr - d) * sca;
        sca *= 0.65f;
    }
    return std::clamp(1.f - 2.2f * occ, 0.35f, 1.f);
}

Vec3 studio_ibl(const Vec3& rd) {
    float up = std::clamp(rd.z, -0.2f, 1.f);
    Vec3 horizon{0.94f, 0.95f, 0.97f};
    Vec3 zenith{0.80f, 0.85f, 0.92f};
    Vec3 col = mix(horizon, zenith, smoothstep(0.0f, 0.85f, std::max(0.f, up)));
    if (rd.z > 0.25f) {
        Vec3 p_ceil = rd / rd.z;
        float sb1 = (1.f - smoothstep(0.45f, 0.75f, std::fabs(p_ceil.x - 0.45f))) *
                    (1.f - smoothstep(0.45f, 0.75f, std::fabs(p_ceil.y + 0.55f)));
        float sb2 = (1.f - smoothstep(0.55f, 0.85f, std::fabs(p_ceil.x + 0.60f))) *
                    (1.f - smoothstep(0.55f, 0.85f, std::fabs(p_ceil.y - 0.25f)));
        col = col + Vec3{1.18f, 1.15f, 1.08f} * (0.58f * sb1) + Vec3{0.88f, 0.96f, 1.12f} * (0.40f * sb2);
    }
    return col;
}

bool trace_scene(const Vec3& ro, const Vec3& rd, const BuiltScene& sc, Hit& best, bool include_floor = true, bool include_fx = true) {
    best.t = 1e30f;
    float t;
    Vec3 n;

    const Material mat_dark_alu{{0.15f, 0.18f, 0.23f}, 0.34f, 0.72f, {0, 0, 0}, 0.18f};
    const Material mat_satin_alu{{0.66f, 0.70f, 0.76f}, 0.26f, 0.82f, {0, 0, 0}, 0.28f};
    const Material mat_chrome{{0.82f, 0.85f, 0.89f}, 0.14f, 0.94f, {0, 0, 0}, 0.45f};
    const Material mat_carriage{sc.cfg.accent, 0.18f, 0.22f, {0, 0, 0}, 0.20f};
    const Material mat_pad_base{{0.12f, 0.15f, 0.20f}, 0.38f, 0.45f, {0, 0, 0}, 0.10f};

    auto try_aabb = [&](const Vec3& bmin, const Vec3& bmax, const Material& m) {
        if (intersect_aabb(ro, rd, bmin, bmax, t, n) && t < best.t) {
            best.t = t; best.normal = n; best.mat = m; best.mat_kind = 0;
        }
    };
    auto try_caps = [&](const Vec3& a, const Vec3& b, float r, const Material& m, int kind = 0) {
        if (intersect_capsule(ro, rd, a, b, r, t, n) && t < best.t) {
            best.t = t; best.normal = n; best.mat = m; best.mat_kind = kind;
        }
    };
    auto try_sph = [&](const Vec3& c, float r, const Material& m, int kind = 0) {
        if (intersect_sphere(ro, rd, c, r, t, n) && t < best.t) {
            best.t = t; best.normal = n; best.mat = m; best.mat_kind = kind;
        }
    };

    // 1. Floor z = 0
    if (include_floor && std::fabs(rd.z) > 1e-7f) {
        float tf = -ro.z / rd.z;
        if (tf > 1e-4f && tf < best.t && tf < 28.f) {
            best.t = tf;
            best.normal = {0.f, 0.f, 1.f};
            best.mat_kind = 1;
        }
    }

    // Quick bounding box cull for gantry workspace + dropped ballast roll zone
    float t_ws; Vec3 n_ws;
    bool hits_ws = intersect_aabb(ro, rd, {-1.85f, -1.65f, -0.05f}, {1.85f, 1.65f, 1.42f}, t_ws, n_ws) ||
                   (std::fabs(ro.x) < 1.85f && std::fabs(ro.y) < 1.65f && ro.z < 1.48f);
    if (!hits_ws) return best.t < 1e29f;

    // 2. 4 Structural corner pillars, baseplates, and top castings
    const float px_arr[2] = {-0.96f, 0.96f};
    const float py_arr[2] = {-0.80f, 0.80f};
    for (float px : px_arr) {
        for (float py : py_arr) {
            try_aabb({px - 0.068f, py - 0.068f, 0.000f}, {px + 0.068f, py + 0.068f, 0.024f}, mat_dark_alu);
            try_aabb({px - 0.026f, py - 0.026f, 0.024f}, {px + 0.026f, py + 0.026f, 1.165f}, mat_satin_alu);
            try_aabb({px - 0.038f, py - 0.038f, 1.160f}, {px + 0.038f, py + 0.038f, 1.225f}, mat_dark_alu);
        }
        // Y-axis side structural beams & chrome linear guide shafts
        try_aabb({px - 0.026f, -0.82f, 1.165f}, {px + 0.026f, 0.82f, 1.205f}, mat_dark_alu);
        try_caps({px, -0.80f, 1.218f}, {px, 0.80f, 1.218f}, 0.0105f, mat_chrome);
    }
    // Rear X tie girder (y = +0.80; front y = -0.80 left open for unobstructed camera sightlines!)
    try_aabb({-0.96f, 0.80f - 0.024f, 1.168f}, {0.96f, 0.80f + 0.024f, 1.206f}, mat_dark_alu);

    // 3. Moving X-Bridge assembly tracking cart_y!
    float cy = sc.f.cart_y;
    try_aabb({-0.96f - 0.044f, cy - 0.072f, 1.176f}, {-0.96f + 0.044f, cy + 0.072f, 1.236f}, mat_dark_alu);
    try_aabb({ 0.96f - 0.044f, cy - 0.072f, 1.176f}, { 0.96f + 0.044f, cy + 0.072f, 1.236f}, mat_dark_alu);
    try_aabb({-0.95f, cy - 0.056f, 1.188f}, {0.95f, cy - 0.032f, 1.218f}, mat_satin_alu);
    try_aabb({-0.95f, cy + 0.032f, 1.188f}, {0.95f, cy + 0.056f, 1.218f}, mat_satin_alu);
    try_caps({-0.94f, cy - 0.044f, 1.226f}, {0.94f, cy - 0.044f, 1.226f}, 0.0085f, mat_chrome);
    try_caps({-0.94f, cy + 0.044f, 1.226f}, {0.94f, cy + 0.044f, 1.226f}, 0.0085f, mat_chrome);

    // 4. Precision Servo Carriage & 2-Axis Spherical Gimbal at (cart_x, cart_y, cart_z)
    float cx = sc.f.cart_x;
    float cz = sc.f.cart_z;
    try_aabb({cx - 0.074f, cy - 0.074f, cz + 0.012f}, {cx + 0.074f, cy + 0.074f, cz + 0.062f}, mat_carriage);
    try_aabb({cx - 0.056f, cy - 0.056f, cz + 0.062f}, {cx + 0.056f, cy + 0.056f, cz + 0.075f}, mat_satin_alu);
    try_aabb({cx - 0.032f, cy - 0.032f, cz - 0.008f}, {cx + 0.032f, cy + 0.032f, cz + 0.014f}, mat_dark_alu);
    try_sph(sc.cable_top, 0.021f, mat_chrome);

    // 5. Braided steel suspension cable & Two-Stage Slung Payload
    Vec3 ppos{sc.f.pay_x, sc.f.pay_y, sc.f.pay_z};
    try_caps(sc.cable_top, ppos, 0.0046f, mat_chrome);
    // Top payload clevis collar
    Vec3 clevis = ppos - sc.cable_dir * 0.048f;
    try_caps(ppos - sc.cable_dir * 0.035f, ppos - sc.cable_dir * 0.058f, 0.014f, mat_dark_alu);

    // Main payload sphere (kind = 2 for oriented titanium instrumentation band!)
    Vec3 pcol = sc.f.violated_so_far ? Vec3{0.92f, 0.10f, 0.12f} : sc.cfg.payload_col;
    Material mat_pay{pcol, 0.15f, 0.14f, {0, 0, 0}, 0.24f};
    try_sph(ppos, 0.052f, mat_pay, 2);

    // Detachable lower gunmetal-steel ballast pod (either docked under payload or falling/resting on floor!)
    if (sc.f.has_drop) {
        Vec3 dpos{sc.f.drop_x, sc.f.drop_y, sc.f.drop_z};
        Material mat_ballast{{0.24f, 0.28f, 0.34f}, 0.20f, 0.78f, {0, 0, 0}, 0.32f};
        if (!sc.f.drop_just_released) {
            float dist_dock = length(dpos - (ppos + sc.cable_dir * 0.076f));
            if (dist_dock < 0.025f) {
                Material mat_latch{{0.96f, 0.62f, 0.06f}, 0.22f, 0.3f, {0.35f, 0.18f, 0.0f}, 0.15f};
                try_caps(ppos + sc.cable_dir * 0.044f, dpos - sc.cable_dir * 0.020f, 0.017f, mat_latch);
            }
        }
        try_sph(dpos, 0.038f, mat_ballast);
    }

    // 6. Target landing sensor pad disk on the floor at (goal_x, goal_y)
    if (intersect_flat_cylinder_z(ro, rd, sc.cfg.goal_x, sc.cfg.goal_y, 0.0f, 0.0035f, 0.115f, t, n) && t < best.t) {
        best.t = t; best.normal = n; best.mat = mat_pad_base; best.mat_kind = 3;
    }

    // 7. Crisp 3D glowing trajectory ribbon & vertical laser plumb line (primary rays only)
    if (include_fx) {
        int n_tr = static_cast<int>(sc.trail.size());
        if (n_tr >= 2) {
            // Bounding box around trail for speed
            Vec3 tmin = sc.trail[0], tmax = sc.trail[0];
            for (const auto& tp : sc.trail) {
                tmin = {std::min(tmin.x, tp.x), std::min(tmin.y, tp.y), std::min(tmin.z, tp.z)};
                tmax = {std::max(tmax.x, tp.x), std::max(tmax.y, tp.y), std::max(tmax.z, tp.z)};
            }
            tmin = tmin - Vec3{0.02f, 0.02f, 0.02f};
            tmax = tmax + Vec3{0.02f, 0.02f, 0.02f};
            float tb_t; Vec3 tb_n;
            if (intersect_aabb(ro, rd, tmin, tmax, tb_t, tb_n) ||
                (ro.x >= tmin.x && ro.x <= tmax.x && ro.y >= tmin.y && ro.y <= tmax.y)) {
                for (int k = 0; k < n_tr - 1; ++k) {
                    float age = float(k + 1) / float(n_tr);
                    float rad = 0.0022f + 0.0038f * age;
                    Vec3 tc = mix({0.38f, 0.76f, 0.98f}, sc.cfg.accent, age);
                    Material m_tr{tc, 0.25f, 0.15f, tc * (0.52f * age), 0.0f};
                    try_caps(sc.trail[k], sc.trail[k + 1], rad, m_tr);
                }
            }
        }
        // Vertical emerald/cyan alignment laser plumb line from payload bottom to floor
        if (ppos.z > 0.07f) {
            bool locked = (sc.f.tip_err < 0.020f && !sc.f.violated_so_far);
            Vec3 lcol = sc.f.violated_so_far ? Vec3{0.95f, 0.22f, 0.24f}
                      : (locked ? Vec3{0.06f, 0.78f, 0.52f} : Vec3{0.08f, 0.58f, 0.92f});
            Material m_laser{lcol, 0.2f, 0.0f, lcol * 1.35f, 0.0f};
            try_caps({ppos.x, ppos.y, 0.004f}, {ppos.x, ppos.y, ppos.z - 0.052f}, 0.0016f, m_laser);
        }
    }

    return best.t < 1e29f;
}

Material evaluate_surface_material(const Vec3& p, const Hit& h, const BuiltScene& sc) {
    if (h.mat_kind == 1) {
        // Precision architectural studio floor tiles + seamless horizon fade
        float gx = p.x / 0.25f;
        float gy = p.y / 0.25f;
        int ix = static_cast<int>(std::floor(gx));
        int iy = static_cast<int>(std::floor(gy));
        float fx = gx - std::floor(gx);
        float fy = gy - std::floor(gy);
        float seam = std::min({fx, 1.f - fx, fy, 1.f - fy});
        float groove = smoothstep(0.006f, 0.020f, seam);

        Vec3 tile_a{0.965f, 0.968f, 0.975f};
        Vec3 tile_b{0.942f, 0.948f, 0.958f};
        Vec3 base = ((ix + iy) & 1) ? tile_a : tile_b;
        base = mix({0.855f, 0.870f, 0.892f}, base, groove);

        // Subtle workspace perimeter boundary rectangle on floor
        float bx = std::fabs(std::fabs(p.x) - 0.96f);
        float by = std::fabs(std::fabs(p.y) - 0.80f);
        if ((bx < 0.008f && std::fabs(p.y) <= 0.808f) || (by < 0.008f && std::fabs(p.x) <= 0.968f)) {
            base = mix(base, {0.55f, 0.63f, 0.74f}, 0.55f);
        }

        Vec3 emis{0.f, 0.f, 0.f};
        // Projected payload laser spot on floor
        float dp_pay = std::hypot(p.x - sc.f.pay_x, p.y - sc.f.pay_y);
        if (dp_pay < 0.025f) {
            bool locked = (sc.f.tip_err < 0.020f && !sc.f.violated_so_far);
            Vec3 lcol = sc.f.violated_so_far ? Vec3{0.95f, 0.22f, 0.24f}
                      : (locked ? Vec3{0.06f, 0.82f, 0.54f} : Vec3{0.08f, 0.58f, 0.92f});
            float spot = 1.f - smoothstep(0.004f, 0.018f, dp_pay);
            emis = emis + lcol * (0.95f * spot);
        }
        // Expanding golden impact ripple when dropped ballast hits the floor!
        if (sc.f.drop_bounce_ring > 0.001f && sc.f.drop_bounce_ring < 0.36f) {
            float dr = std::hypot(p.x - sc.f.drop_x, p.y - sc.f.drop_y);
            float ring = 1.f - smoothstep(0.004f, 0.016f, std::fabs(dr - sc.f.drop_bounce_ring));
            float fade = 1.f - sc.f.drop_bounce_ring / 0.36f;
            emis = emis + Vec3{0.98f, 0.65f, 0.12f} * (ring * fade * 1.1f);
        }

        float dist = std::hypot(p.x, p.y);
        float refl = 0.15f * (1.f - smoothstep(1.6f, 4.5f, dist));
        return {base, 0.32f, 0.04f, emis, refl};
    }
    if (h.mat_kind == 2) {
        // Payload sphere with oriented brushed-titanium instrumentation band & dual racing stripe
        Vec3 ppos{sc.f.pay_x, sc.f.pay_y, sc.f.pay_z};
        Vec3 rel = normalize(p - ppos);
        float axial = dot(rel, sc.cable_dir);
        if (std::fabs(axial) < 0.19f) {
            // Machined dark-titanium sensor belt
            if (std::fabs(axial) < 0.045f) {
                return {{0.82f, 0.86f, 0.90f}, 0.18f, 0.90f, {0, 0, 0}, 0.40f};
            }
            return {{0.16f, 0.19f, 0.24f}, 0.28f, 0.78f, {0, 0, 0}, 0.25f};
        }
        return h.mat;
    }
    if (h.mat_kind == 3) {
        // Target landing sensor plate at (goal_x, goal_y)
        float r = std::hypot(p.x - sc.cfg.goal_x, p.y - sc.cfg.goal_y);
        bool locked = (sc.f.tip_err < 0.020f && !sc.f.violated_so_far);
        Vec3 ring_col = sc.f.violated_so_far ? Vec3{0.95f, 0.20f, 0.22f}
                      : (locked ? Vec3{0.06f, 0.85f, 0.54f} : Vec3{0.10f, 0.68f, 0.95f});
        // 2.0 cm inner target ring & 6.0 cm outer ring & crosshairs
        float r2 = 1.f - smoothstep(0.0018f, 0.0042f, std::fabs(r - 0.020f));
        float r6 = 1.f - smoothstep(0.0015f, 0.0038f, std::fabs(r - 0.060f));
        float r_edge = 1.f - smoothstep(0.002f, 0.005f, std::fabs(r - 0.110f));
        float cross_h = (r < 0.085f && r > 0.008f) ?
            std::max(1.f - smoothstep(0.001f, 0.0028f, std::fabs(p.x - sc.cfg.goal_x)),
                     1.f - smoothstep(0.001f, 0.0028f, std::fabs(p.y - sc.cfg.goal_y))) * 0.45f : 0.f;
        Vec3 base = h.mat.albedo;
        Vec3 emis{0.f, 0.f, 0.f};
        if (r < 0.020f && locked) {
            emis = emis + ring_col * 0.35f;
        }
        float glow = std::max({r2 * 1.25f, r6 * 0.55f, cross_h});
        base = mix(base, {0.72f, 0.78f, 0.85f}, r_edge * 0.6f);
        emis = emis + ring_col * glow;
        return {base, 0.28f, 0.45f, emis, 0.18f};
    }
    return h.mat;
}

inline Vec3 reflect_vec(const Vec3& I, const Vec3& N) {
    return I - N * (2.f * dot(N, I));
}

// Linear value that maps to exact sRGB 255 under aces_srgb_byte
constexpr float PURE_WHITE_HDR = 12.0f;

Vec3 trace_pixel_ray(const Vec3& ro, const Vec3& rd, const BuiltScene& sc) {
    const Vec3 pure_bg{PURE_WHITE_HDR, PURE_WHITE_HDR, PURE_WHITE_HDR};
    Hit h;
    if (!trace_scene(ro, rd, sc, h, true, true)) {
        return pure_bg;
    }

    Vec3 p = ro + rd * h.t;
    Vec3 v = -rd;
    Material m = evaluate_surface_material(p, h, sc);

    // Direct PBR + environment sky specular
    const Vec3 L1 = normalize({0.48f, -0.62f, 1.18f});
    const Vec3 L2 = normalize({-0.68f, -0.32f, 0.88f});
    const Vec3 L3 = normalize({-0.20f, 0.88f, 0.54f});

    bool near_scene = (std::fabs(p.x) < 1.85f && std::fabs(p.y) < 1.65f);
    float sh = near_scene ? calc_soft_shadow(p + h.normal * 0.003f, L1, sc) : 1.0f;
    float ao = near_scene ? calc_ao(p, h.normal, sc) : 1.0f;

    Vec3 f0 = mix({0.04f, 0.04f, 0.04f}, m.albedo, m.metallic);
    Vec3 diff_col = m.albedo * (1.f - m.metallic);
    float alpha = std::max(0.045f, m.roughness * m.roughness);
    float alpha2 = alpha * alpha;

    auto eval_light = [&](const Vec3& L, const Vec3& lcol, float shadow_mult) -> Vec3 {
        float ndl = std::max(dot(h.normal, L), 0.f);
        if (ndl <= 0.f) return {0, 0, 0};
        Vec3 H = normalize(L + v);
        float ndh = std::max(dot(h.normal, H), 0.f);
        float ndv = std::max(dot(h.normal, v), 1e-3f);
        float vdh = std::max(dot(v, H), 0.f);
        float denom = ndh * ndh * (alpha2 - 1.f) + 1.f;
        float D = alpha2 / (3.14159265f * denom * denom + 1e-6f);
        Vec3 F = f0 + (Vec3{1.f, 1.f, 1.f} - f0) * std::pow(1.f - vdh, 5.f);
        float k = (m.roughness + 1.f) * (m.roughness + 1.f) * 0.125f;
        float G = (ndl / (ndl * (1.f - k) + k)) * (ndv / (ndv * (1.f - k) + k));
        Vec3 spec = F * (D * G / std::max(4.f * ndl * ndv, 1e-4f));
        Vec3 kd = (Vec3{1.f, 1.f, 1.f} - F) * (1.f - m.metallic);
        return (kd * diff_col * (1.f / 3.14159265f) + spec) * lcol * (ndl * shadow_mult);
    };

    Vec3 col = m.emission;
    col = col + eval_light(L1, {2.45f, 2.40f, 2.32f}, sh);
    col = col + eval_light(L2, {0.80f, 0.88f, 1.02f}, 0.45f + 0.55f * ao);
    col = col + eval_light(L3, {0.68f, 0.72f, 0.80f}, ao);

    Vec3 sky_amb = mix({0.58f, 0.62f, 0.68f}, {0.85f, 0.90f, 0.97f}, 0.5f + 0.5f * h.normal.z);
    col = col + diff_col * sky_amb * (0.44f * ao);

    // 1-bounce glossy reflection (for floor Fresnel reflection & metallic gantry parts!)
    float ndv = std::max(dot(h.normal, v), 0.f);
    Vec3 F_env = f0 + (Vec3{1.f, 1.f, 1.f} - f0) * std::pow(1.f - ndv, 5.f);
    Vec3 rdir = reflect_vec(rd, h.normal);
    if (m.reflectivity > 0.02f) {
        Hit rh;
        Vec3 rcol;
        if (trace_scene(p + h.normal * 0.003f, rdir, sc, rh, false, false)) {
            Vec3 rp = p + h.normal * 0.003f + rdir * rh.t;
            Material rm = evaluate_surface_material(rp, rh, sc);
            float r_ndl = std::max(dot(rh.normal, L1), 0.f);
            rcol = rm.emission + rm.albedo * (0.45f + 0.75f * r_ndl);
        } else {
            rcol = studio_ibl(rdir);
        }
        Vec3 refl_weight = mix(F_env, Vec3{1.f, 1.f, 1.f}, 0.35f) * m.reflectivity * (1.f - 0.55f * m.roughness);
        col = mix(col, rcol, std::clamp((refl_weight.x + refl_weight.y + refl_weight.z) / 3.f, 0.f, 0.65f));
    } else {
        col = col + studio_ibl(rdir) * F_env * (1.f - m.roughness) * 0.35f;
    }

    // Translucent 3D epistemic uncertainty Fresnel shell around payload when V_theta > 0!
    if (sc.f.param_unc > 0.06f) {
        Vec3 ppos{sc.f.pay_x, sc.f.pay_y, sc.f.pay_z};
        float halo_r = 0.056f + 0.068f * std::min(sc.f.param_unc, 1.15f);
        float th0, th1;
        Vec3 oc = ro - ppos;
        float b = dot(oc, rd);
        float disc = b * b - (dot(oc, oc) - halo_r * halo_r);
        if (disc > 0.f) {
            th0 = -b - std::sqrt(disc);
            if (th0 > 1e-4f && th0 < h.t) {
                Vec3 hn = (ro + rd * th0 - ppos) / halo_r;
                float rim = std::pow(1.f - std::abs(dot(hn, v)), 2.4f);
                float strength = std::min(0.48f, 0.42f * sc.f.param_unc) * (0.18f + 0.82f * rim);
                col = mix(col, Vec3{0.22f, 0.72f, 0.98f} * 1.15f, strength);
            }
        }
    }

    // Seamless Apple-keynote #FFFFFF studio cyclorama fade on the floor!
    if (h.mat_kind == 1) {
        float dist = std::max(std::fabs(p.x) / 1.32f, std::fabs(p.y) / 1.16f);
        float fog = smoothstep(0.86f, 1.38f, dist);
        // Brighten sunlit unshadowed floor smoothly into pure white cyclorama while preserving crisp soft shadows!
        Vec3 lit_floor = mix(Vec3{0.82f, 0.84f, 0.88f} * (0.45f + 0.55f * sh * ao), pure_bg, 0.55f * sh * ao);
        col = mix(col, lit_floor, 0.38f);
        col = mix(col, pure_bg, fog);
    }
    return col;
}

inline uint8_t aces_srgb_byte(float x) {
    if (x >= 8.0f) return 255;
    x *= 0.88f;
    float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    float mapped = std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.f, 1.f);
    float srgb = std::pow(mapped, 1.f / 2.2f);
    return static_cast<uint8_t>(std::clamp(srgb * 255.f + 0.5f, 0.f, 255.f));
}

void render_frame(const BuiltScene& sc, int frame_idx, int total_frames, std::vector<uint8_t>& out_rgb) {
    const int W = sc.cfg.width;
    const int H = sc.cfg.height;
    out_rgb.resize(static_cast<size_t>(W) * H * 3);

    // Smooth unobstructed open-front cinematic dolly/orbit camera
    float prog = total_frames > 1 ? float(frame_idx) / float(total_frames - 1) : 0.6f;
    float az_deg = -13.0f + sc.cfg.cam_orbit_deg * std::sin(prog * 3.14159265f * 0.90f - 0.35f);
    float az = az_deg * (3.14159265f / 180.f);
    float rad = 2.86f;
    Vec3 target{0.03f + 0.06f * sc.f.cart_x, 0.03f + 0.05f * sc.f.cart_y, 0.54f};
    Vec3 eye{
        target.x + rad * std::sin(az),
        target.y - rad * std::cos(az),
        1.42f
    };

    Vec3 fwd = normalize(target - eye);
    Vec3 right = normalize(cross(fwd, {0.f, 0.f, 1.f}));
    Vec3 up = cross(right, fwd);
    float fov_scale = std::tan(36.0f * 0.5f * 3.14159265f / 180.f);
    float aspect = float(W) / float(H);

    // Supersampling: ss=1 (1x), ss=2 (2x diagonal RGSS), ss=4 (4x RGSS)
    const float rgss4[4][2] = {
        {0.125f, 0.375f}, {0.625f, 0.125f},
        {0.375f, 0.875f}, {0.875f, 0.625f}
    };
    const float rgss2[2][2] = {
        {0.25f, 0.25f}, {0.75f, 0.75f}
    };
    const int n_samples = (sc.cfg.ss >= 4) ? 4 : ((sc.cfg.ss >= 2) ? 2 : 1);

    unsigned int n_threads = std::max(1u, std::min(12u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    pool.reserve(n_threads);

    for (unsigned int tid = 0; tid < n_threads; ++tid) {
        pool.emplace_back([&, tid]() {
            for (int y = static_cast<int>(tid); y < H; y += static_cast<int>(n_threads)) {
                uint8_t* row_ptr = out_rgb.data() + static_cast<size_t>(y) * W * 3;
                for (int x = 0; x < W; ++x) {
                    Vec3 accum{0.f, 0.f, 0.f};
                    for (int s = 0; s < n_samples; ++s) {
                        float ox = (n_samples == 4) ? rgss4[s][0] : ((n_samples == 2) ? rgss2[s][0] : 0.5f);
                        float oy = (n_samples == 4) ? rgss4[s][1] : ((n_samples == 2) ? rgss2[s][1] : 0.5f);
                        float ndc_x = ((float(x) + ox) / float(W) * 2.f - 1.f) * aspect * fov_scale;
                        float ndc_y = (1.f - (float(y) + oy) / float(H) * 2.f) * fov_scale;
                        Vec3 rd = normalize(fwd + right * ndc_x + up * ndc_y);
                        accum = accum + trace_pixel_ray(eye, rd, sc);
                    }
                    accum = accum / float(n_samples);
                    row_ptr[x * 3 + 0] = aces_srgb_byte(accum.x);
                    row_ptr[x * 3 + 1] = aces_srgb_byte(accum.y);
                    row_ptr[x * 3 + 2] = aces_srgb_byte(accum.z);
                }
            }
        });
    }
    for (auto& th : pool) th.join();
}

} // namespace

int main(int argc, char** argv) {
    // Usage: raytrace_gantry <input_spec.txt> <output_raw_rgb_or_dash>
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <spec_file> <output_rgb_path_or_->\n", argv[0]);
        return 1;
    }
    std::ifstream in(argv[1]);
    if (!in) {
        std::fprintf(stderr, "Cannot open spec file: %s\n", argv[1]);
        return 1;
    }

    SceneConfig cfg;
    int n_frames = 0;
    int stride = 1;
    in >> cfg.width >> cfg.height >> cfg.ss >> cfg.goal_x >> cfg.goal_y
       >> cfg.accent.x >> cfg.accent.y >> cfg.accent.z
       >> cfg.payload_col.x >> cfg.payload_col.y >> cfg.payload_col.z
       >> cfg.cam_orbit_deg >> n_frames >> stride;

    std::vector<FrameData> frames(n_frames);
    for (int i = 0; i < n_frames; ++i) {
        FrameData& f = frames[i];
        in >> f.cart_x >> f.cart_y >> f.cart_z
           >> f.pay_x >> f.pay_y >> f.pay_z
           >> f.tip_err >> f.swing_deg >> f.param_unc
           >> f.has_drop >> f.drop_x >> f.drop_y >> f.drop_z
           >> f.drop_just_released >> f.drop_bounce_ring >> f.violated_so_far;
    }

    FILE* out = nullptr;
    bool to_stdout = (std::strcmp(argv[2], "-") == 0);
    if (to_stdout) {
        out = stdout;
    } else {
        out = std::fopen(argv[2], "wb");
        if (!out) {
            std::fprintf(stderr, "Cannot open output file: %s\n", argv[2]);
            return 1;
        }
    }

    std::vector<uint8_t> rgb;
    for (int idx = 0; idx < n_frames; idx += stride) {
        BuiltScene sc;
        sc.f = frames[idx];
        sc.cfg = cfg;
        sc.cable_top = {sc.f.cart_x, sc.f.cart_y, sc.f.cart_z - 0.008f};
        sc.cable_dir = normalize(Vec3{sc.f.pay_x, sc.f.pay_y, sc.f.pay_z} - sc.cable_top);

        // Subsample 3D trajectory ribbon (smooth 2-step segments over last 80 steps)
        int start_k = std::max(0, idx - 80);
        for (int k = start_k; k <= idx; k += 2) {
            sc.trail.push_back({frames[k].pay_x, frames[k].pay_y, frames[k].pay_z});
        }
        if (sc.trail.empty() || length(sc.trail.back() - Vec3{sc.f.pay_x, sc.f.pay_y, sc.f.pay_z}) > 1e-4f) {
            sc.trail.push_back({sc.f.pay_x, sc.f.pay_y, sc.f.pay_z});
        }

        render_frame(sc, idx, n_frames, rgb);
        std::fwrite(rgb.data(), 1, rgb.size(), out);
    }

    if (!to_stdout) std::fclose(out);
    return 0;
}
