#pragma once

#include <csc_dec.h>
#include <cstdio>
#include <filesystem>

struct FileInput : ISeqInStream {
    FILE *file;
    static int read(void *stream, void *buf, size_t *size) {
        FILE *file = static_cast<FileInput *>(stream)->file;
        *size = fread(buf, 1, *size, file);
        return ferror(file) ? READ_ERROR : 0;
    }
};

struct FileOutput : ISeqOutStream {
    FILE *file;
    static size_t write(void *stream, const void *buf, size_t size) {
        return fwrite(buf, 1, size, static_cast<FileOutput *>(stream)->file);
    }
};

inline int showProgress(void *, UInt64 in, UInt64 out) {
    fprintf(stderr, "\r%llu -> %llu", (unsigned long long)in, (unsigned long long)out);
    return 0;
}

inline bool decode(FILE *in, FILE *out) {
    uint8_t buf[CSC_PROP_SIZE];
    if (fread(buf, 1, sizeof(buf), in) != sizeof(buf))
        return false;
    FileInput input{{FileInput::read}, in};
    FileOutput output{{FileOutput::write}, out};
    ICompressProgress progress{showProgress};
    CSCProps props;
    CSCDec_ReadProperties(&props, buf);
    auto decoder = CSCDec_Create(&props, &input, nullptr);
    if (!decoder)
        return false;
    int result = CSCDec_Decode(decoder, &output, &progress);
    CSCDec_Destroy(decoder);
    return result == 0;
}

template <class Operation> int processFile(const char *src, const char *dst, Operation operation) {
    std::error_code error;
    if (std::filesystem::equivalent(src, dst, error)) {
        fprintf(stderr, "Input and output are the same file\n");
        return 1;
    }
    FILE *in = fopen(src, "rb");
    if (!in) {
        perror(src);
        return 1;
    }
    FILE *out = fopen(dst, "wb");
    if (!out) {
        perror(dst);
        fclose(in);
        return 1;
    }
    bool ok = operation(in, out);
    fclose(in);
    if (fclose(out) || !ok) {
        fprintf(stderr, "\nCannot process %s. Check the file format and output path.\n", src);
        return 1;
    }
    fputc('\n', stderr);
    return 0;
}
