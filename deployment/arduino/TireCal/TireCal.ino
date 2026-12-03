#include "edge.h"
#include <stdlib.h>
#include <string.h>

Edge engine;
char line[512];
unsigned used = 0;
bool overflow = false;

// USB Serial: seq, omega[4], mask[4], drive[4], brake[4], imu
void setup() {
    Serial.begin(230400);
}

void loop() {
    while (Serial.available()) {
        char c = (char)Serial.read();
        if (c == '\r') continue;
        if (c != '\n') {
            if (used < sizeof(line) - 1 && !overflow) line[used++] = c;
            else overflow = true;
            continue;
        }
        if (overflow) {
            used = 0;
            overflow = false;
            Serial.println("ERR,overflow");
            continue;
        }

        line[used] = 0;
        used = 0;
        char* p = line;
        char* end;
        unsigned long seq = strtoul(p, &end, 10);
        if (end == p || *end != ',') {
            Serial.println("ERR,seq");
            continue;
        }
        p = end + 1;

        float v[17];
        bool ok = true;
        for (int i = 0; i < 17; i++) {
            v[i] = strtof(p, &end);
            if (end == p || !isfinite(v[i]) || (i < 16 ? *end != ',' : *end != 0)) {
                ok = false;
                break;
            }
            p = end + 1;
        }
        if (!ok) {
            Serial.println("ERR,input");
            continue;
        }
        for (int i = 4; i < 8; i++)
            if (v[i] != 0 && v[i] != 1) ok = false;
        if (!ok) {
            Serial.println("ERR,mask");
            continue;
        }

        static unsigned long prev = 0;
        static bool first = true;
        if (!first && seq != prev + 1) {
            engine.head = engine.count = 0;
        }
        first = false;
        prev = seq;

        Frame f;
        for (int i = 0; i < 4; i++) {
            f.omega[i] = v[i];
            f.mask[i] = v[i + 4];
            f.drive[i] = v[i + 8];
            f.brake[i] = v[i + 12];
        }
        f.imu = v[16];

        float force[4];
        unsigned long t = micros();
        bool ready = engine.push(f, force);
        unsigned long elapsed = micros() - t;
        Serial.print(seq);
        if (!ready) {
            Serial.println(",WARMUP");
            continue;
        }
        for (int i = 0; i < 4; i++) {
            Serial.print(',');
            Serial.print(force[i], 4);
        }
        Serial.print(',');
        Serial.println(elapsed);
    }
}
