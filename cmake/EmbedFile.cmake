# EmbedFile.cmake
#
# Compiles data files into the binary: at CMake CONFIGURE time (so the header exists right after
# `cmake -B build`) every file is read and written into one generated C++ header, as
#
#     inline constexpr unsigned char <name>[] = "\x2f\x2a..." "\x21\x20...";   // the file's bytes
#     inline constexpr std::size_t   <name>_size = sizeof(<name>) - 1;         // its length
#
# so there is nothing to ship or to find on disk at run time, and `<name>` lives in .rodata (no copy at start-up).
#
# Origin: copied from MohammadRaziei/httpp (cmake/EmbedFile.cmake), itself based on liburlparser's EmbedFile.cmake.
# In libgsp it is meant for the browser assets of the plotting layer (three.module.min.js, gsp.js, ...), which
# EmbedTemplate.cmake (text only, one std::string each, built at start-up) is not suited for.
#
# Why it looks like this:
#   * one string literal per chunk, glued by the compiler's adjacent-literal concatenation: a single huge literal
#     chokes MSVC. A minified bundle such as three.module.min.js is one line of several hundred KB, so a chunk is
#     a fixed number of bytes (32), whatever the file looks like;
#   * every byte is written as a \xNN escape: binary-safe (a PNG has NUL bytes, `file(READ)` as text would stop at
#     them), no source-charset or trigraph surprises, no \x-escape swallowing the next hex digit;
#   * byte arrays are the default everywhere (-DGSP_EMBED_AS_ARRAY=OFF gives string literals): MSVC refuses long
#     literals and the others warn (-Woverlength-strings) for anything over 64 KB. Same names, same sizes; the cost is
#     compile time (measured in httpp with GCC: a 1.5 MB bundle takes ~4.6 s as an array instead of ~0.9 s as a
#     string literal, once per build).
#     Note: arrays were tested with GCC and MSVC in httpp's CI; for much bigger files: .incbin / an object file via the linker.
#
# COMPRESS (optional keyword of embed_files): the files of that call are gzip-compressed at configure time and the
# gzip bytes are what gets embedded, so the library is smaller and a server can send them as they are, with
# Content-Encoding: gzip, and no work per request. Such a call declares two more constants per file:
#
#     inline constexpr std::size_t name_raw_size = <size of the original file>;
#     inline constexpr bool        name_is_gzip  = true or false;
#
# and `name`, `name_size` hold the gzip bytes when name_is_gzip is true, the original bytes when it is false. Code that
# uses a COMPRESS call must check name_is_gzip, because -DGSP_EMBED_COMPRESS=OFF (for a debugger, or a CMake whose
# zlib is odd) turns compression off for every call, and so does a CMake older than 3.18 (file(ARCHIVE_CREATE) is
# missing there; a warning is printed once). A call without COMPRESS is unchanged and declares neither.
#   * The gzip is made by CMake itself (file(ARCHIVE_CREATE ... FORMAT raw COMPRESSION GZip), no Python, no tool from
#     the system). It writes the current time into the 4 MTIME bytes of the header, so those are set to zero here:
#     the same file then gives the same bytes on every build. CMake's zlib packs about 1 percent worse than gzip -9.
#     One deflate stream at level 9, no zopfli or other recompressor.
#
# Usage:
#   include(EmbedFile)
#   embed_files(
#       OUTPUT    ${CMAKE_CURRENT_BINARY_DIR}/generated/data.hpp
#       NAMESPACE gsp::assets
#       [COMPRESS]
#       FILES     some_name /path/to/file   other_name /path/to/other)

include_guard(GLOBAL)

set(_EMBED_FILE_MODULE_DIR "${CMAKE_CURRENT_LIST_DIR}")

# Byte arrays everywhere: one code path on every compiler, and no -Woverlength-strings (the Swagger UI bundle is
# ~1.5 MB; string literals are only guaranteed up to 64 KB, and MSVC refuses long ones).
option(GSP_EMBED_AS_ARRAY "Embed data files as byte arrays instead of string literals" ON)
# Only the embed_files() calls that pass COMPRESS are affected (see above).
option(GSP_EMBED_COMPRESS "Embed the files of embed_files(... COMPRESS) gzip-compressed" ON)

# one file -> the C++ declarations in <out_var>. COMPRESS is TRUE for a file of an embed_files(... COMPRESS) call.
function(_embed_one NAME PATH COMPRESS OUT_VAR)
    if(NOT EXISTS "${PATH}")
        message(FATAL_ERROR "embed_files: ${PATH} does not exist")
    endif()
    file(SIZE "${PATH}" _raw_size)
    set(_gzip FALSE)
    if(COMPRESS AND GSP_EMBED_COMPRESS AND NOT CMAKE_VERSION VERSION_LESS 3.18 AND _raw_size GREATER 0)
        set(_gz "${CMAKE_CURRENT_BINARY_DIR}/embed_tmp/${NAME}.gz")
        file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/embed_tmp")
        file(ARCHIVE_CREATE OUTPUT "${_gz}" PATHS "${PATH}" FORMAT raw COMPRESSION GZip COMPRESSION_LEVEL 9)
        file(READ "${_gz}" _hex HEX)
        file(SIZE "${_gz}" _size)
        # the header is 1f 8b 08 <flags> <4 bytes MTIME> ...: 8 hex digits at offset 8 are the time, make them zero
        string(SUBSTRING "${_hex}" 0 8 _hex_head)
        string(SUBSTRING "${_hex}" 16 -1 _hex_rest)
        set(_hex "${_hex_head}00000000${_hex_rest}")
        file(REMOVE "${_gz}")
        set(_gzip TRUE)
    else()
        file(SIZE "${PATH}" _size)
        file(READ "${PATH}" _hex HEX)
    endif()

    if(GSP_EMBED_AS_ARRAY)
        set(_chunk 24)
        set(_one "([0-9a-f][0-9a-f])")
    else()
        set(_chunk 32)
    endif()
    # the file is cut into whole chunks plus a shorter tail, each handled on its own (the tail can't be matched
    # by a regex without a chunk-sized repeat, and CMake's regex has no {n})
    math(EXPR _rem "${_size} % ${_chunk}")
    math(EXPR _head_chars "(${_size} - ${_rem}) * 2")
    string(SUBSTRING "${_hex}" 0 ${_head_chars} _head)
    string(SUBSTRING "${_hex}" ${_head_chars} -1 _tail)

    if(GSP_EMBED_AS_ARRAY)
        string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _head "${_head}")
        string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _tail "${_tail}")
        string(REPEAT "0x[0-9a-f][0-9a-f]," ${_chunk} _unit)
        string(REGEX REPLACE "(${_unit})" "    \\1\n" _head "${_head}")
        if(_rem GREATER 0)
            set(_tail "    ${_tail}\n")
        endif()
        set(_decl "inline constexpr unsigned char ${NAME}[] = {\n${_head}${_tail}};\ninline constexpr std::size_t ${NAME}_size = sizeof(${NAME});")
        if(_size EQUAL 0) # a zero-size array is ill-formed (MSVC C2466): one dummy byte, the size stays 0
            set(_decl "inline constexpr unsigned char ${NAME}[1] = {0};\ninline constexpr std::size_t ${NAME}_size = 0;")
        endif()
    else()
        string(REGEX REPLACE "([0-9a-f][0-9a-f])" "\\\\x\\1" _head "${_head}")
        string(REGEX REPLACE "([0-9a-f][0-9a-f])" "\\\\x\\1" _tail "${_tail}")
        string(REPEAT "\\\\x[0-9a-f][0-9a-f]" ${_chunk} _unit)
        string(REGEX REPLACE "(${_unit})" "    \"\\1\"\n" _head "${_head}")
        if(_rem GREATER 0)
            set(_tail "    \"${_tail}\"\n")
        endif()
        if(_size EQUAL 0)
            set(_head "    \"\"\n")
        endif()
        set(_decl "inline constexpr unsigned char ${NAME}[] =\n${_head}${_tail};\ninline constexpr std::size_t ${NAME}_size = sizeof(${NAME}) - 1;")
    endif()
    if(COMPRESS)
        string(APPEND _decl "\ninline constexpr std::size_t ${NAME}_raw_size = ${_raw_size};")
        if(_gzip)
            string(APPEND _decl "\ninline constexpr bool ${NAME}_is_gzip = true;")
        else()
            string(APPEND _decl "\ninline constexpr bool ${NAME}_is_gzip = false;")
        endif()
    endif()
    set(${OUT_VAR} "${_decl}" PARENT_SCOPE)
endfunction()

function(embed_files)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "COMPRESS" "OUTPUT;NAMESPACE" "FILES")
    if(ARG_UNPARSED_ARGUMENTS OR ARG_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR "embed_files: unknown or incomplete arguments: ${ARG_UNPARSED_ARGUMENTS} ${ARG_KEYWORDS_MISSING_VALUES}")
    endif()
    if(NOT ARG_OUTPUT OR NOT ARG_NAMESPACE OR NOT ARG_FILES)
        message(FATAL_ERROR "embed_files: OUTPUT, NAMESPACE and FILES <name> <path> ... are required")
    endif()
    if(ARG_COMPRESS AND GSP_EMBED_COMPRESS AND CMAKE_VERSION VERSION_LESS 3.18)
        get_property(_warned GLOBAL PROPERTY _GSP_EMBED_COMPRESS_WARNED)
        if(NOT _warned)
            message(WARNING "embed_files: COMPRESS needs CMake 3.18 (file(ARCHIVE_CREATE)); embedding the files uncompressed. "
                            "Check <name>_is_gzip before sending them with Content-Encoding: gzip.")
            set_property(GLOBAL PROPERTY _GSP_EMBED_COMPRESS_WARNED TRUE)
        endif()
    endif()
    list(LENGTH ARG_FILES _n)
    math(EXPR _odd "${_n} % 2")
    if(_odd)
        message(FATAL_ERROR "embed_files: FILES takes pairs of <name> <path>")
    endif()

    set(CONTENT "")
    set(_i 0)
    while(_i LESS _n)
        math(EXPR _j "${_i} + 1")
        list(GET ARG_FILES ${_i} _name)
        list(GET ARG_FILES ${_j} _path)
        _embed_one("${_name}" "${_path}" "${ARG_COMPRESS}" _decl)
        string(APPEND CONTENT "${_decl}\n\n")
        # a changed data file re-runs CMake, which regenerates the header
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_path}")
        math(EXPR _i "${_i} + 2")
    endwhile()

    set(NAMESPACE "${ARG_NAMESPACE}")
    get_filename_component(_outdir "${ARG_OUTPUT}" DIRECTORY)
    file(MAKE_DIRECTORY "${_outdir}")
    # configure_file only rewrites the header when its content changed, so an unchanged file costs no rebuild
    configure_file("${_EMBED_FILE_MODULE_DIR}/utils/embedded_files.in.hpp" "${ARG_OUTPUT}" @ONLY)
endfunction()
