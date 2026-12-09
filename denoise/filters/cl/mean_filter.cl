__kernel void mean_filter(
    __global const int *input,
    __global float *output,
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

    int x_start = clamp(x - k, 0, width - 1);
    int x_end = clamp(x + k, 0, width - 1);
    int y_start = clamp(y - k, 0, height - 1);
    int y_end = clamp(y + k, 0, height - 1);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    int count = 0;

    for (int yy = y_start; yy <= y_end; yy++) {
        int row_base = yy * width;
        for (int xx = x_start; xx <= x_end; xx++) {
            int pidx = (row_base + xx) * 3;
            sum0 += (float)input[pidx];
            sum1 += (float)input[pidx + 1];
            sum2 += (float)input[pidx + 2];
            count++;
        }
    }

    float inv_count = 1.0f / (float)count;
    int out_idx = (y * width + x) * 3;
    output[out_idx] = sum0 * inv_count;
    output[out_idx + 1] = sum1 * inv_count;
    output[out_idx + 2] = sum2 * inv_count;
}

