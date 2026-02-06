#include <vector>
#include <iostream>
#include <fstream>


uint32_t swap_endian(uint32_t val) {
    val = ((val << 8) & 0xFF00FF00) | ((val >> 8) & 0xFF00FF);
    return (val << 16) | (val >> 16);
}
void read_mnist_images(std::string filename, std::vector<std::vector<double>>& images) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) throw std::runtime_error("Cannot open file!");

    uint32_t magic = 0, num_imgs = 0, rows = 0, cols = 0;
    file.read((char*)&magic, 4);
    file.read((char*)&num_imgs, 4);
    file.read((char*)&rows, 4);
    file.read((char*)&cols, 4);

    num_imgs = swap_endian(num_imgs);
    rows = swap_endian(rows);
    cols = swap_endian(cols);

    std::cout << "Reading " << num_imgs << " images (" << rows << "x" << cols << ")...\n";

    images.resize(num_imgs, std::vector<double>(rows * cols));

    for (int i = 0; i < num_imgs; ++i) {
        for (int p = 0; p < rows * cols; ++p) {
            unsigned char pixel = 0;
            file.read((char*)&pixel, 1);
            
            images[i][p] = (double)pixel / 255.0; 
        }
    }
}

void read_mnist_labels(std::string filename, std::vector<int>& labels) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) throw std::runtime_error("Cannot open file!");

    uint32_t magic = 0, num_items = 0;
    file.read((char*)&magic, 4);
    file.read((char*)&num_items, 4);
    num_items = swap_endian(num_items);

    labels.resize(num_items);
    for (int i = 0; i < num_items; ++i) {
        unsigned char label = 0;
        file.read((char*)&label, 1);
        labels[i] = (int)label;
    }
}