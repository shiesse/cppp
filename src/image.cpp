#include "image.hpp"
#include "common.hpp"

#include <array>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace cppp {

Image::Image(int w, int h) : width(w), height(h) {
    if (w <= 0 || h <= 0) throw std::invalid_argument("Размеры изображения должны быть положительными");
    const auto count = static_cast<unsigned long long>(w) * static_cast<unsigned long long>(h);
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(Pixel)) {
        throw std::length_error("Изображение слишком большое");
    }
    pixels.resize(static_cast<std::size_t>(count));
}

namespace {
std::uint16_t u16(const std::array<unsigned char, 54>& h, std::size_t p) {
    return static_cast<std::uint16_t>(h[p] | (static_cast<std::uint16_t>(h[p + 1]) << 8));
}
std::uint32_t u32(const std::array<unsigned char, 54>& h, std::size_t p) {
    return static_cast<std::uint32_t>(h[p]) |
           (static_cast<std::uint32_t>(h[p + 1]) << 8) |
           (static_cast<std::uint32_t>(h[p + 2]) << 16) |
           (static_cast<std::uint32_t>(h[p + 3]) << 24);
}
void put_u16(std::array<unsigned char, 54>& h, std::size_t p, std::uint16_t v) {
    h[p] = static_cast<unsigned char>(v & 0xff);
    h[p + 1] = static_cast<unsigned char>((v >> 8) & 0xff);
}
void put_u32(std::array<unsigned char, 54>& h, std::size_t p, std::uint32_t v) {
    h[p] = static_cast<unsigned char>(v & 0xff);
    h[p + 1] = static_cast<unsigned char>((v >> 8) & 0xff);
    h[p + 2] = static_cast<unsigned char>((v >> 16) & 0xff);
    h[p + 3] = static_cast<unsigned char>((v >> 24) & 0xff);
}

} // namespace

Image load_bmp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Не удалось открыть BMP: " + path);
    std::array<unsigned char, 54> header{};
    in.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()));
    if (in.gcount() != static_cast<std::streamsize>(header.size()) || header[0] != 'B' || header[1] != 'M') {
        throw std::runtime_error("Некорректный BMP-заголовок: " + path);
    }

    const std::uint32_t pixel_offset = u32(header, 10);
    const std::uint32_t dib_size = u32(header, 14);
    const std::int32_t raw_width = static_cast<std::int32_t>(u32(header, 18));
    const std::int32_t raw_height = static_cast<std::int32_t>(u32(header, 22));
    const std::uint16_t planes = u16(header, 26);
    const std::uint16_t bits_per_pixel = u16(header, 28);
    const std::uint32_t compression = u32(header, 30);
    if (dib_size < 40 || raw_width <= 0 || raw_height == 0 || planes != 1 ||
        (bits_per_pixel != 24 && bits_per_pixel != 32) || compression != 0) {
        throw std::runtime_error("Поддерживаются только несжатые BMP 24/32 bpp: " + path);
    }
    const int width = raw_width;
    const int height = raw_height < 0 ? -raw_height : raw_height;
    Image image(width, height);
    const int bytes_per_pixel = bits_per_pixel / 8;
    const std::size_t row_bytes = static_cast<std::size_t>(width) * bytes_per_pixel;
    const std::size_t stride = (row_bytes + 3U) & ~std::size_t(3U);
    std::vector<unsigned char> row(stride);
    in.seekg(static_cast<std::streamoff>(pixel_offset), std::ios::beg);
    if (!in) throw std::runtime_error("Некорректное смещение пиксельных данных в BMP: " + path);

    for (int file_y = 0; file_y < height; ++file_y) {
        in.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(row.size()));
        if (!in) throw std::runtime_error("BMP обрезан: " + path);
        const int y = raw_height > 0 ? height - 1 - file_y : file_y;
        for (int x = 0; x < width; ++x) {
            const std::size_t p = static_cast<std::size_t>(x) * bytes_per_pixel;
            image.at(x, y) = Pixel{row[p + 2], row[p + 1], row[p]};
        }
    }
    return image;
}

void save_bmp(const Image& image, const std::string& path) {
    if (image.width <= 0 || image.height <= 0 ||
        image.pixels.size() != static_cast<std::size_t>(image.width) * image.height) {
        throw std::invalid_argument("Нельзя сохранить изображение с некорректными размерами");
    }
    const std::size_t row_bytes = static_cast<std::size_t>(image.width) * 3U;
    const std::size_t stride = (row_bytes + 3U) & ~std::size_t(3U);
    const std::uint64_t image_bytes = stride * static_cast<std::uint64_t>(image.height);
    if (image_bytes + 54U > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("BMP больше 4 ГБ не поддерживается");
    }
    std::array<unsigned char, 54> header{};
    header[0] = 'B';
    header[1] = 'M';
    put_u32(header, 2, static_cast<std::uint32_t>(54U + image_bytes));
    put_u32(header, 10, 54U);
    put_u32(header, 14, 40U);
    put_u32(header, 18, static_cast<std::uint32_t>(image.width));
    put_u32(header, 22, static_cast<std::uint32_t>(image.height));
    put_u16(header, 26, 1U);
    put_u16(header, 28, 24U);
    put_u32(header, 34, static_cast<std::uint32_t>(image_bytes));

    ensure_parent_directory(path);
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Не удалось создать BMP: " + path);
    out.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    std::vector<unsigned char> row(stride, 0);
    for (int y = image.height - 1; y >= 0; --y) {
        for (int x = 0; x < image.width; ++x) {
            const Pixel& pixel = image.at(x, y);
            const std::size_t p = static_cast<std::size_t>(x) * 3U;
            row[p] = pixel.b;
            row[p + 1] = pixel.g;
            row[p + 2] = pixel.r;
        }
        out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
    }
    if (!out) throw std::runtime_error("Ошибка при записи BMP: " + path);
}

Image make_test_image(int width, int height, unsigned seed) {
    Image image(width, height);
    const double cx = (width - 1) * 0.5;
    const double cy = (height - 1) * 0.5;
    const double radius = 0.28 * std::min(width, height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const unsigned hash = static_cast<unsigned>(x) * 73856093U ^
                                  static_cast<unsigned>(y) * 19349663U ^ seed * 83492791U;
            const int noise = static_cast<int>((hash >> 8U) & 31U) - 15;
            int r = width > 1 ? x * 190 / (width - 1) + 35 : 100;
            int g = height > 1 ? y * 190 / (height - 1) + 30 : 100;
            int b = 70 + (x + y) % 90;
            const double dx = x - cx;
            const double dy = y - cy;
            if (dx * dx + dy * dy < radius * radius) {
                r = 220 + noise / 2;
                g = 55 + noise;
                b = 35 + noise;
            }
            if ((x / std::max(1, width / 12)) % 2 == 0 &&
                (y / std::max(1, height / 12)) % 2 == 0) {
                b += 35;
            }
            auto clip = [](int value) { return static_cast<std::uint8_t>(std::max(0, std::min(255, value))); };
            image.at(x, y) = Pixel{clip(r + noise), clip(g + noise), clip(b + noise)};
        }
    }
    return image;
}

} // namespace cppp
