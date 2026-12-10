#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cppp {

struct Pixel {
    std::uint8_t r = 0;
    std::uint8_t g = 0;
    std::uint8_t b = 0;
};

struct Image {
    int width = 0;
    int height = 0;
    std::vector<Pixel> pixels;

    Image() = default;
    Image(int w, int h);
    Pixel& at(int x, int y) { return pixels[static_cast<std::size_t>(y) * width + x]; }
    const Pixel& at(int x, int y) const { return pixels[static_cast<std::size_t>(y) * width + x]; }
};

Image load_bmp(const std::string& path);
void save_bmp(const Image& image, const std::string& path);
Image make_test_image(int width, int height, unsigned seed = 3);

} // namespace cppp
