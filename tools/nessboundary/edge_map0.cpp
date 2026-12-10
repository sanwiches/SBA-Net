#include <cstdint>
#include <cstring>
#include <cstddef>

extern "C" void ness_map0_edge(
    const int64_t* labels,
    uint8_t* mark,
    int h,
    int w
) {
    const size_t total =
        static_cast<size_t>(h) * w;

    std::memset(mark, 0, total);

    for (int m = 0; m < h; ++m) {
        for (int n = 0; n < w; ++n) {

            const size_t idx =
                static_cast<size_t>(m) * w + n;

            bool vertical = false;
            bool horizontal = false;

            if (m >= 1 && m < h - 1) {
                const size_t up = idx - w;
                const size_t down = idx + w;

                vertical =
                    labels[up] != labels[down] &&
                    mark[up] == 0 &&
                    mark[down] == 0;
            }

            if (n >= 1 && n < w - 1) {
                const size_t left = idx - 1;
                const size_t right = idx + 1;

                horizontal =
                    labels[left] != labels[right] &&
                    mark[left] == 0 &&
                    mark[right] == 0;
            }

            // 保持 Python 版本及官方扫描逻辑的条件优先级
            if ((mark[idx] == 0 && vertical) || horizontal) {
                mark[idx] = 255;
            }
        }
    }
}
