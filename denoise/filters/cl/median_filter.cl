#ifndef MAX_WINDOW
#define MAX_WINDOW 441
#endif

__kernel void median_filter(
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

    for (int c = 0; c < 3; c++) {
        int window[MAX_WINDOW];
        int idx = 0;

        for (int yy = y_start; yy <= y_end; yy++) {
            int row_base = yy * width;
            for (int xx = x_start; xx <= x_end; xx++) {
                if (idx < MAX_WINDOW) {
                    window[idx++] = input[(row_base + xx) * 3 + c];
                }
            }
        }

        for (int i = 1; i < idx; i++) {
            int key = window[i];
            int j = i - 1;
            while (j >= 0 && window[j] > key) {
                window[j + 1] = window[j];
                j--;
            }
            window[j + 1] = key;
        }

        float med;
        if (idx % 2 == 0) {
            med = (window[idx / 2 - 1] + window[idx / 2]) * 0.5f;
        } else {
            med = (float)window[idx / 2];
        }
        output[(y * width + x) * 3 + c] = med;
    }
}

