__kernel void weighted_filter(
    __global const int *input,
    __global float *output,
    __global const float *weights,
    const int width,
    const int height,
    const int k
)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }

    int kernel_size = 2 * k + 1;
    int x_start = clamp(x - k, 0, width - 1);
    int x_end = clamp(x + k, 0, width - 1);
    int y_start = clamp(y - k, 0, height - 1);
    int y_end = clamp(y + k, 0, height - 1);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float weight_sum = 0.0f;

    for (int yy = y_start; yy <= y_end; yy++) {
        int row_base = yy * width;
        int krow = (yy - y + k) * kernel_size;
        for (int xx = x_start; xx <= x_end; xx++) {
            float w = weights[krow + (xx - x + k)];
            int pidx = (row_base + xx) * 3;
            sum0 += (float)input[pidx] * w;
            sum1 += (float)input[pidx + 1] * w;
            sum2 += (float)input[pidx + 2] * w;
            weight_sum += w;
        }
    }

    float inv_weight = weight_sum > 0.0f ? (1.0f / weight_sum) : 1.0f;
    int out_idx = (y * width + x) * 3;
    output[out_idx] = sum0 * inv_weight;
    output[out_idx + 1] = sum1 * inv_weight;
    output[out_idx + 2] = sum2 * inv_weight;
}

