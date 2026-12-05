#ifndef PHOSPHOR_BSDFS_H
#define PHOSPHOR_BSDFS_H

#ifdef __OPENCL_C_VERSION__

#include "common/constants.h"
#include "common/random.h"
#include "common/typedefs.h"
#include "common/utils.h"

inline float4 reflect(float4 incoming, float4 normal) {
    return normalize(incoming - 2.0f * dot(incoming, normal) * normal);
}

inline float4 safe_reflect(float4 dir, float4 normal, float4 geom_normal) {
    float4 reflected = reflect(dir, normal);
    if (dot(reflected, geom_normal) <= 0.0f) {
        reflected = reflected - dot(reflected, geom_normal) * geom_normal;
        reflected = normalize(reflected);
    }
    return reflected;
}

// sample a microfacet normal from the GGX Visible Normal Distribution (VNDF)
// returns the sampled microfacet normal in world space
// reference: "Sampling the GGX Distribution of Visible Normals", Heitz 2018
inline float4 ggx_sample_vndf(RngState *rng, float4 normal, float4 geom_normal, float4 view, f32 roughness,
                              bool allow_transmission) {
    if (dot(view, normal) <= 0.0f)
        normal = geom_normal;
    f32 alpha = roughness * roughness;

    float4 tangent, bitangent;
    make_tbn(normal, &tangent, &bitangent);

    // transform the view direction into the hemisphere space aligned with the normal
    float4 view_local = normalize((float4)(dot(view, tangent), dot(view, bitangent), dot(view, normal), 0.0f));
    // stretch the view direction by alpha to account for anisotropy of the GGX lobe
    float4 view_stretched = normalize((float4)(alpha * view_local.x, alpha * view_local.y, view_local.z, 0.0f));
    f32 len_sq = view_stretched.x * view_stretched.x + view_stretched.y * view_stretched.y;
    // build an orthonormal basis in the projected plane perpendicular to view_stretched
    float4 T1 = (len_sq > 0.0f)
                    ? (float4)(-view_stretched.y, view_stretched.x, 0.0f, 0.0f) * rsqrt(len_sq)
                    : (float4)(1.0f, 0.0f, 0.0f, 0.0f);
    float4 T2 = cross(view_stretched, T1);
    f32 s = 0.5f * (1.0f + view_stretched.z);

    float4 microfacet_normal_world;
    for (u32 attempts = 0; attempts < GGX_SAMPLING_ATTEMPTS; attempts++) {
        f32 u1 = random_float(rng);
        f32 u2 = random_float(rng);

        // sample a point on a unit disk, then remap to the hemisphere
        f32 r = sqrt(u1);
        f32 phi = 2.0f * PI * u2;
        f32 t1 = r * cos(phi);
        f32 t2 = r * sin(phi);
        // blend between uniform hemisphere and cosine-weighted hemisphere
        t2 = (1.0f - s) * sqrt(fmax(0.0f, 1.0f - t1 * t1)) + s * t2;

        // compute the half-vector in the stretched tangent space
        f32 nh_z_sq = fmax(0.0f, 1.0f - t1 * t1 - t2 * t2);
        float4 nh = t1 * T1 + t2 * T2 + sqrt(nh_z_sq) * view_stretched;

        // un-stretch and normalize to recover the microfacet normal in world space
        float4 ne_local = normalize((float4)(alpha * nh.x, alpha * nh.y, fmax(0.0f, nh.z), 0.0f));
        microfacet_normal_world = normalize(ne_local.x * tangent + ne_local.y * bitangent + ne_local.z * normal);

        if (allow_transmission)
            return microfacet_normal_world;

        // for opaque reflection, reject samples that would reflect into the surface
        float4 reflected = reflect(-view, microfacet_normal_world);
        if (dot(reflected, geom_normal) >= 0.0f)
            return microfacet_normal_world;
    }

    // fallback to the shading normal if all attempts failed
    return normal;
}

// Smith G1 masking function for the GGX microfacet distribution
// G1 gives the fraction of microfacets visible from a given direction
// reference: "Microfacet Models for Refraction through Rough Surfaces", Walter et al., eq. 34
inline f32 smith_g1_ggx(f32 cos_theta, f32 alpha) {
    if (cos_theta <= 0.0f)
        return 0.0f;
    f32 alpha_sq = alpha * alpha;

    return 2.0f * cos_theta / (cos_theta + sqrt(alpha_sq + (1.0f - alpha_sq) * cos_theta * cos_theta));
}

inline f32 pow5(f32 x) {
    f32 x2 = x * x;
    return x2 * x2 * x;
}

// Schlick's approximation for the Fresnel reflectance of a dielectric
inline f32 fresnel_schlick(f32 r0, float4 incoming, float4 normal) {
    f32 cos_theta = fabs(dot(incoming, normal));
    return r0 + (1.0f - r0) * pow5(1.0f - cos_theta);
}

inline float4 fresnel_schlick4(float4 r0, float4 incoming, float4 normal) {
    f32 cos_theta = fabs(dot(incoming, normal));
    return r0 + (1.0f - r0) * pow5(1.0f - cos_theta);
}

inline f32 fresnel_dielectric(f32 ior_1, f32 ior_2, float4 incoming, float4 normal, bool *is_tir) {
    *is_tir = false;
    if (fabs(ior_1 - ior_2) < EPS)
        return 0.0f;

    f32 cos_i = clamp(fabs(dot(incoming, normal)), 0.0f, 1.0f);
    f32 eta = ior_1 / ior_2;
    f32 sin2_t = eta * eta * fmax(0.0f, 1.0f - cos_i * cos_i);
    if (sin2_t >= 1.0f) {
        *is_tir = true;
        return 1.0f;
    }

    f32 cos_t = sqrt(1.0f - sin2_t);
    f32 r_parl = (ior_2 * cos_i - ior_1 * cos_t) / (ior_2 * cos_i + ior_1 * cos_t);
    f32 r_perp = (ior_1 * cos_i - ior_2 * cos_t) / (ior_1 * cos_i + ior_2 * cos_t);

    return 0.5f * (r_parl * r_parl + r_perp * r_perp);
}

inline float4 refract(float4 incoming, float4 normal, f32 eta1, f32 eta2, bool *is_tir) {
    if (dot(incoming, normal) > 0.0f)
        normal = -normal;
    if (fabs(eta1 - eta2) < EPS) {
        *is_tir = false;
        return normalize(incoming);
    }
    f32 eta = eta1 / eta2;
    f32 n_dot_i = dot(incoming, normal);
    f32 sin_t2 = eta * eta * fmax(0.0f, 1.0f - n_dot_i * n_dot_i);

    if (sin_t2 > 1.0f) {
        *is_tir = true;
        return reflect(incoming, normal);
    }
    *is_tir = false;
    float4 refracted = eta * incoming - (eta * n_dot_i + sqrt(1.0f - sin_t2)) * normal;

    return normalize(refracted);
}

// GGX normal distribution function
inline f32 ggx_ndf(f32 n_dot_h, f32 alpha) {
    f32 alpha_sq = alpha * alpha;
    f32 d = n_dot_h * n_dot_h * (alpha_sq - 1.0f) + 1.0f;
    return alpha_sq / fmax(PI * d * d, EPS);
}

#endif // __OPENCL_C_VERSION__

#endif // PHOSPHOR_BSDFS_H
