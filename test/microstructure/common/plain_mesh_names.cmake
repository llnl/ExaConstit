# Rewrites the mesh file names of the mechanics decks copied into a test scratch directory for an
# MFEM built without zlib (MFEM_USE_ZLIB undefined). Included at test time by the setup scripts
# of the end-to-end chains (test_labeling.cmake, the microstructure hook chain in
# test/CMakeLists.txt) after they copy the decks, and only when MFEM has no zlib.
#
# Why: the decks name the serial grain meshes the generator writes as "<base>.mesh.gz", the name
# it uses when it compresses them. Without zlib the generator writes a plain file and drops the
# ".gz" from the name (WriteSerialMesh, src/microstructure/io/output_writer.hpp), so a deck
# naming "<base>.mesh.gz" would point at a file that does not exist. Every quoted name ending in
# ".mesh.gz" in the copied decks becomes the plain ".mesh" name; comments are left as they are.
#
# Input: MS_DECK_DIR, the scratch directory holding the copied *.toml decks.
if(NOT MS_DECK_DIR)
    message(FATAL_ERROR "plain_mesh_names.cmake: MS_DECK_DIR is not set")
endif()
file(GLOB _ms_plain_decks "${MS_DECK_DIR}/*.toml")
foreach(_ms_plain_deck ${_ms_plain_decks})
    file(READ "${_ms_plain_deck}" _ms_plain_text)
    string(REPLACE ".mesh.gz\"" ".mesh\"" _ms_plain_new "${_ms_plain_text}")
    if(NOT _ms_plain_new STREQUAL _ms_plain_text)
        file(WRITE "${_ms_plain_deck}" "${_ms_plain_new}")
    endif()
endforeach()
