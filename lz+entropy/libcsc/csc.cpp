#include <csc_enc.h>
#include <csc_options.h>
#include <csc_stdio.h>
#include <string_view>
#include <algorithm>

static bool encode(FILE *in, FILE *out, const CSCProps &props) {
    uint8_t buf[CSC_PROP_SIZE];
    CSCEnc_WriteProperties(&props, buf, 0);
    if (fwrite(buf, 1, sizeof(buf), out) != sizeof(buf))
        return false;
    FileInput input{{FileInput::read}, in};
    FileOutput output{{FileOutput::write}, out};
    ICompressProgress progress{showProgress};
    auto encoder = CSCEnc_Create(&props, &output, nullptr);
    if (!encoder)
        return false;
    bool ok = CSCEnc_Encode(encoder, &input, &progress) == 0 && CSCEnc_Encode_Flush(encoder) == 0;
    CSCEnc_Destroy(encoder);
    return ok;
}

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
        std::puts("CSC " CSC_VERSION);
        return 0;
    }
    if (argc < 4) {
        fprintf(
            stderr,
            "CSC " CSC_VERSION
            "\nUsage: %s c|d [-m1..5] [-d32k..1024m] [-fdelta0] [-fexe0] [-ftxt0] input output\n",
            argv[0]);
        return 1;
    }
    const char *src = argv[argc - 2], *dst = argv[argc - 1];
    if (std::string(argv[1]) == "d")
        return processFile(src, dst, decode);

    try {
        if (std::string(argv[1]) != "c")
            throw std::invalid_argument("Expected c or d");
        uint32_t dict = 64000000;
        int level = 2;
        bool delta = true, exe = true, text = true;
        for (int i = 2; i < argc - 2; ++i) {
            std::string arg = argv[i];
            if (arg.compare(0, 2, "-m") == 0)
                level = number(arg, 1, 5);
            else if (arg.compare(0, 2, "-d") == 0)
                dict = number(arg, 32768, 1 << 30);
            else if (arg == "-fdelta0")
                delta = false;
            else if (arg == "-fexe0")
                exe = false;
            else if (arg == "-ftxt0")
                text = false;
            else
                throw std::invalid_argument("Invalid option: " + arg);
        }
        CSCProps props;
        CSCEncProps_Init(&props, std::min<uint64_t>(dict, std::filesystem::file_size(src)), level);
        props.DLTFilter = delta;
        props.EXEFilter = exe;
        props.TXTFilter = text;
        fprintf(stderr, "Estimated memory usage: %llu MiB\n",
                CSCEnc_EstMemUsage(&props) / 1048576ull);
        return processFile(src, dst, [&](FILE *in, FILE *out) { return encode(in, out, props); });
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
