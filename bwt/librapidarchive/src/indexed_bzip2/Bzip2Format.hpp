#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>


namespace bzip2
{
constexpr auto MAGIC_BITS_BLOCK = 0x314159265359ULL;  /* bcd(pi) */
constexpr auto MAGIC_BITS_EOS = 0x177245385090ULL;    /* bcd(sqrt(pi)) */
constexpr auto MAGIC_BITS_SIZE = 48;
constexpr std::string_view MAGIC_BYTES_BZ2 = "BZh";
constexpr auto STREAM_HEADER_BITS = 32U;


/**
 * @param headerBits The first 32 bits of a bzip2 stream: the 24-bit "BZh" magic followed by the level byte.
 */
[[nodiscard]] constexpr bool
isBzip2StreamHeader( const uint64_t headerBits )
{
    constexpr auto BZH = ( static_cast<uint64_t>( MAGIC_BYTES_BZ2[0] ) << 16U )
                         | ( static_cast<uint64_t>( MAGIC_BYTES_BZ2[1] ) << 8U )
                         | static_cast<uint64_t>( MAGIC_BYTES_BZ2[2] );
    constexpr auto HEADER_MASK = uint64_t{ 0xFFFFFF00U };
    const auto level = headerBits & 0xFFU;
    return ( ( headerBits & HEADER_MASK ) == ( BZH << 8U ) )
           && ( level >= static_cast<uint64_t>( '1' ) )
           && ( level <= static_cast<uint64_t>( '9' ) );
}

/* Constants for huffman coding */
static constexpr uint32_t MAX_GROUPS = 6;
static constexpr int GROUP_SIZE = 50;       /* 64 would have been more efficient */
static constexpr int MAX_HUFCODE_BITS = 20; /* Longest huffman code allowed */
static constexpr size_t MAX_SYMBOLS = 258;  /* 256 literals + RUNA + RUNB */
static constexpr uint16_t SYMBOL_RUNA = 0;
static constexpr uint16_t SYMBOL_RUNB = 1;

/* bzip2 levels 1-9 use blocks of at most 100000 to 900000 bytes before the BWT. */
static constexpr size_t MAX_BLOCK_SIZE = 900000;

/**
 * @return Whether @p offsets is the canonical single-entry index of an empty bzip2 stream.
 *
 * An empty stream has no data block, so its only block entry is the EOS block. Callers may use either the
 * EOS bit offset or zero, which means "look after the stream header". The decoded offset must be zero;
 * otherwise this is a truncated index that starts at a later EOS, which is not an empty stream.
 */
template<typename BitReader>
[[nodiscard]] inline bool
isEmptyBzip2BlockMap( const std::map<uint64_t, uint64_t>& offsets,
                      BitReader&                          bitReader )
{
    if ( offsets.size() != 1 ) {
        return false;
    }
    const auto& [compressedOffset, decodedOffset] = *offsets.begin();
    if ( ( decodedOffset != 0 ) || !bitReader.seekable() ) {
        return false;
    }

    const auto compressedBits = bitReader.size();
    if ( !compressedBits ) {
        return false;
    }
    if ( *compressedBits == 0 ) {
        return compressedOffset == 0;
    }

    /* Only the stream header end or zero as its alias may identify the empty stream. Accepting an arbitrary EOS
     * offset would also accept the final EOS of a nonempty stream as a one-entry empty-stream index. */
    const auto magicOffset = ( static_cast<uint64_t>( MAGIC_BYTES_BZ2.size() ) + 1U ) * 8U;
    if ( ( compressedOffset != 0 ) && ( compressedOffset != magicOffset ) ) {
        return false;
    }
    if ( magicOffset + MAGIC_BITS_SIZE > *compressedBits ) {
        return false;
    }

    const auto oldPosition = bitReader.tell();
    try {
        bitReader.seek( static_cast<long long int>( magicOffset ) );
        const auto firstMagic = bitReader.read( MAGIC_BITS_SIZE );
        bitReader.seek( static_cast<long long int>( oldPosition ) );
        return firstMagic == MAGIC_BITS_EOS;
    } catch ( ... ) {
        try {
            bitReader.seek( static_cast<long long int>( oldPosition ) );
        } catch ( ... ) {}
        throw;
    }
}


/**
 * Validate block offsets before importing them.
 *
 * The last entry is the end sentinel and must be preceded by an EOS block. Otherwise, the index is incomplete,
 * for example because it was exported for only a decoded range. Accepting it would silently treat the last data
 * block as EOS and truncate the output. The first entry must start at decoded offset zero so that the beginning
 * of the stream remains accessible.
 */
template<typename BitReader>
inline void
validateBzip2BlockOffsets( std::map<uint64_t, uint64_t>& offsets,
                           BitReader&                    bitReader )
{
    const auto emptyStream = isEmptyBzip2BlockMap( offsets, bitReader );
    if ( ( offsets.size() < 2 ) && !emptyStream ) {
        throw std::invalid_argument( "Block offset map must contain at least one valid block and one EOS block!" );
    }
    if ( offsets.empty() || ( offsets.begin()->second != 0 ) ) {
        throw std::invalid_argument( "The first block offset must map compressed offset 0 to decoded offset 0!" );
    }
    for ( auto it = std::next( offsets.begin() ); it != offsets.end(); ++it ) {
        if ( it->second < std::prev( it )->second ) {
            throw std::invalid_argument( "Decoded block offsets must be non-decreasing!" );
        }
    }

    /* A complete index starts with the first data block directly after the stream header. Renumbering the
     * decoded offsets of an index whose first block was removed would otherwise pass the checks above. */
    constexpr auto STREAM_HEADER_SIZE_IN_BITS = ( MAGIC_BYTES_BZ2.size() + 1 ) * 8U;
    if ( !emptyStream && ( offsets.begin()->first != STREAM_HEADER_SIZE_IN_BITS ) ) {
        throw std::invalid_argument( "The first block offset must point to the block directly after the "
                                     "stream header!" );
    }

    if ( bitReader.seekable() && ( offsets.size() >= 2 ) ) {
        {
            /* Legacy indexes from v0.16.2 end with the final EOS block instead of a trailing sentinel.
             * Normalize them by appending the sentinel at the byte-aligned end of that EOS block. */
            const auto lastIt = std::prev( offsets.end() );
            const auto lastOffsetInBits = lastIt->first;
            const auto legacyOldPosition = bitReader.tell();
            bool lastIsEOS = false;
            try {
                bitReader.seek( static_cast<long long int>( lastOffsetInBits ) );
                lastIsEOS = bitReader.read( MAGIC_BITS_SIZE ) == MAGIC_BITS_EOS;
            } catch ( const std::exception& ) {
                lastIsEOS = false;
            }
            bitReader.seek( static_cast<long long int>( legacyOldPosition ) );
            if ( lastIsEOS ) {
                constexpr auto EOS_BLOCK_BITS = MAGIC_BITS_SIZE + 32U;
                if ( lastOffsetInBits > std::numeric_limits<uint64_t>::max() - EOS_BLOCK_BITS - 7U ) {
                    throw std::invalid_argument( "The legacy EOS block offset is out of range!" );
                }
                const auto eosEndInBits = ( lastOffsetInBits + EOS_BLOCK_BITS + 7U ) & ~uint64_t{ 7U };
                const auto lastDecodedOffset = lastIt->second;
                if ( !offsets.emplace( eosEndInBits, lastDecodedOffset ).second ) {
                    throw std::invalid_argument( "The legacy block offset index has a duplicate EOS end offset!" );
                }
            }
        }

        const auto eosOffsetInBits = std::prev( offsets.end(), 2 )->first;
        const auto oldPosition = bitReader.tell();
        bool eosMagic = false;
        try {
            bitReader.seek( static_cast<long long int>( eosOffsetInBits ) );
            eosMagic = bitReader.read( MAGIC_BITS_SIZE ) == MAGIC_BITS_EOS;
        } catch ( const std::exception& ) {
            eosMagic = false;
        }
        bitReader.seek( static_cast<long long int>( oldPosition ) );
        if ( !eosMagic ) {
            throw std::invalid_argument( "The block offset index is incomplete: the last entry is not "
                                         "preceded by an EOS block!" );
        }

        /* An index for only the first of several concatenated streams also ends with a valid EOS. Check whether
         * a further stream starts at the sentinel so that such an index is not accepted as a complete file. */
        const auto sentinelOffsetInBits = std::prev( offsets.end() )->first;
        const auto sizeInBits = bitReader.size();
        bool followsAnotherStream = false;
        if ( sizeInBits && ( sentinelOffsetInBits <= *sizeInBits )
             && ( *sizeInBits - sentinelOffsetInBits >= 32 ) ) {
            try {
                bitReader.seek( static_cast<long long int>( sentinelOffsetInBits ) );
                followsAnotherStream = isBzip2StreamHeader( bitReader.read( STREAM_HEADER_BITS ) );
            } catch ( const std::exception& ) {
                followsAnotherStream = false;
            }
        }
        bitReader.seek( static_cast<long long int>( oldPosition ) );
        if ( followsAnotherStream ) {
            throw std::invalid_argument( "The block offset index is incomplete: another bzip2 stream "
                                         "follows the last indexed one!" );
        }
    }
}
}  // namespace bzip2
