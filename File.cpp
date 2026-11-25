#include "File.h"
#include "neuralnetwork.h"
#include <iostream>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

void ReadImage(Image& img, std::string& path)
{
    if (path.empty())
        return;
    int can = 1;
    int width;
    int height;
    unsigned char* data = stbi_load(path.c_str(), &width, &height, &can, 1);
    if (!data) {
        std::cerr << "Erreur de chargement de l'image: " << path << std::endl;
        return;
    }
    if (width != std::sqrt(png_Size) || height != std::sqrt(png_Size)) {
        std::cerr << "taille de l image " << path << " pas bon : " << width << " : " << height << std::endl;
        stbi_image_free(data);
        exit(1);
    }
    if (img.input.neurals.size() != png_Size) {
        std::cerr << "taille de l image input:" << img.input.neurals.size() << std::endl;
        stbi_image_free(data);
        exit(1);
    }

    for (int y = 0; y < std::sqrt(png_Size); y++) {
        for (int x = 0; x < std::sqrt(png_Size); x++) {
            Neural& n = img.input.neurals[y * width + x];
            n.value = data[y * width + x] / 255.0;
        }
    }
    stbi_image_free(data);
}