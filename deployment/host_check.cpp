#include "arduino/TireCal/edge.h"
#include <iostream>
#include <sstream>
#include <string>
#include <iomanip>

int main() {
    Edge e;
    std::string line;
    std::getline(std::cin, line);

    while (std::getline(std::cin, line)) {
        std::stringstream ss(line);
        float v[17];
        for (int i = 0; i < 17; i++) {
            std::string s;
            if (!std::getline(ss, s, ',')) return 2;
            v[i] = std::stof(s);
        }

        Frame f;
        for (int i = 0; i < 4; i++) {
            f.omega[i] = v[i];
            f.mask[i] = v[i + 4];
            f.drive[i] = v[i + 8];
            f.brake[i] = v[i + 12];
        }
        f.imu = v[16];

        float y[4];
        if (e.push(f, y)) {
            std::cout << std::setprecision(9) << y[0] << ',' << y[1] << ','
                      << y[2] << ',' << y[3] << '\n';
        }
    }
}
