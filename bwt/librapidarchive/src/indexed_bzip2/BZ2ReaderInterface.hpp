#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <optional>

#include <core/BlockMap.hpp>
#include <core/FileUtils.hpp>                    // writeAll
#include <filereader/FileReader.hpp>

#include "IndexFileFormat.hpp"

#ifdef WITH_PYTHON_SUPPORT
    #include <filereader/Python.hpp>
#endif

using std::size_t;


namespace indexed_bzip2
{
class BZ2ReaderInterface :
    public rapidgzip::FileReader
{
public:
    using WriteFunctor = std::function<void ( const void*, uint64_t )>;
    using BlockOffsetCallback = rapidgzip::BlockMap::BlockOffsetCallback;

public:
    ~BZ2ReaderInterface() override = default;

    [[nodiscard]] size_t
    read( char*  outputBuffer,
          size_t nBytesToRead ) final
    {
        return static_cast<size_t>( read( -1, outputBuffer, nBytesToRead ) );
    }

    /**
     * @param[out] outputBuffer should at least be large enough to hold @p nBytesToRead bytes.
     *             If it is not null, @p nBytesToRead must fit into size_t because the output buffer
     *             and pointer arithmetic are size_t-sized.
     * @return number of bytes read or skipped
     */
    uintmax_t
    read( const int       outputFileDescriptor = -1,
          char* const     outputBuffer         = nullptr,
          const uintmax_t nBytesToRead       = std::numeric_limits<uintmax_t>::max() )
    {
        if ( ( outputBuffer != nullptr ) && ( nBytesToRead > std::numeric_limits<size_t>::max() ) ) {
            throw std::invalid_argument( "Requested more bytes than size_t can address for a non-null output buffer!" );
        }

        const auto writeFunctor =
            [nBytesDecoded = uintmax_t( 0 ), outputFileDescriptor, outputBuffer]
            ( const void* const buffer,
              uint64_t    const size ) mutable
            {
                auto* const currentBufferPosition =
                    outputBuffer == nullptr ? nullptr : outputBuffer + static_cast<size_t>( nBytesDecoded );
                const auto errorCode = rapidgzip::writeAll( outputFileDescriptor, currentBufferPosition, buffer, size );
                if ( errorCode != 0 ) {
                    std::stringstream message;
                    message << "Failed to write all bytes because of: " << strerror( errorCode )
                            << " (" << errorCode << ")";
                    throw std::runtime_error( std::move( message ).str() );
                }
                nBytesDecoded += size;
            };

        uintmax_t nBytesDecoded = 0;
        while ( nBytesDecoded < nBytesToRead ) {
            const auto remaining = nBytesToRead - nBytesDecoded;
            const auto nBytesToReadInChunk = static_cast<size_t>(
                std::min<uintmax_t>( remaining, std::numeric_limits<size_t>::max() ) );
            const auto nBytesDecodedInChunk = read( writeFunctor, nBytesToReadInChunk );
            nBytesDecoded += nBytesDecodedInChunk;
            if ( nBytesDecodedInChunk < nBytesToReadInChunk ) {
                break;
            }
        }
        return nBytesDecoded;
    }

    virtual size_t
    read( const WriteFunctor& writeFunctor,
          size_t              nBytesToRead = std::numeric_limits<size_t>::max() ) = 0;

    /* BZip2 specific methods */

    [[nodiscard]] std::optional<uintmax_t>
    size() const override
    {
        if ( !m_blockMap.finalized() ) {
            return std::nullopt;
        }
        return m_blockMap.back().second;
    }

    [[nodiscard]] bool
    blockOffsetsComplete() const
    {
        return m_blockMap.finalized();
    }

    /**
     * @return vectors of block data: offset in file, offset in decoded data
     *         (cumulative size of all prior decoded blocks).
     */
    virtual std::map<uint64_t, uint64_t>
    blockOffsets()
    {
        if ( !m_blockMap.finalized() ) {
            read();
        }

        return m_blockMap.blockOffsets();
    }

    /**
     * Same as @ref blockOffsets but it won't force calculation of all blocks and simply returns
     * what is available at call time.
     * @return vectors of block data: offset in file, offset in decoded data
     *         (cumulative size of all prior decoded blocks).
     */
    [[nodiscard]] virtual std::map<uint64_t, uint64_t>
    availableBlockOffsets() const
    {
        return m_blockMap.blockOffsets();
    }

    virtual void
    setBlockOffsets( std::map<uint64_t, uint64_t> offsets ) = 0;

    /**
     * Called for each newly appended block offset in compressed bits and decoded bytes. Duplicate insertions and
     * imported maps do not notify; callers that need those entries should read availableBlockOffsets().
     */
    void
    setBlockOffsetCallback( BlockOffsetCallback callback )
    {
        m_blockMap.setBlockOffsetCallback( std::move( callback ) );
    }

    void
    importIndex( rapidgzip::UniqueFileReader indexFile )
    {
        setBlockOffsets( readBzip2Index( std::move( indexFile ) ) );
    }

    void
    exportIndex( const WriteFunctor& checkedWrite )
    {
        writeBzip2Index( blockOffsets(),
                         [&checkedWrite] ( const void* buffer, size_t size )
                         { checkedWrite( buffer, size ); } );
    }

#ifdef WITH_PYTHON_SUPPORT
    void
    importIndex( PyObject* pythonObject )
    {
        importIndex( std::make_unique<rapidgzip::PythonFileReader>( pythonObject ) );
    }

    void
    exportIndex( PyObject* pythonObject )
    {
        const auto file = std::make_unique<rapidgzip::PythonFileReader>( pythonObject );
        exportIndex(
            [&file] ( const void* buffer, uint64_t size )
            {
                if ( file->write( reinterpret_cast<const char*>( buffer ), size ) != size ) {
                    throw std::runtime_error( "Failed to write data to index!" );
                }
            } );
    }
#endif

    /**
     * @return number of processed bits of compressed bzip2 input file stream
     * @note Bzip2 is block based and blocks are currently read fully, meaning that the granularity
     *       of the returned position is ~100-900kB. It's only useful for a rough estimate.
     */
    [[nodiscard]] virtual uintmax_t
    tellCompressed() const = 0;

    void
    setShowProfileOnDestruction( bool showProfileOnDestruction )
    {
        m_showProfileOnDestruction = showProfileOnDestruction;
    }

protected:
    bool m_showProfileOnDestruction{ false };
    rapidgzip::BlockMap m_blockMap;
};
}  // namespace indexed_bzip2
