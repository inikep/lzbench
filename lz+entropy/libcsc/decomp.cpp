#include <csc_stdio.h>
#include <string_view>

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
        std::puts("decomp " CSC_VERSION);
        return 0;
    }
    if (argc != 3) {
        fprintf(stderr, "decomp " CSC_VERSION "\nUsage: %s input output\n", argv[0]);
        return 1;
    }
    return processFile(argv[1], argv[2], decode);
}
