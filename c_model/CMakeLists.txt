cmake_minimum_required(VERSION 3.14)
project(ldpc_decoder LANGUAGES CXX)


# Enable C++11
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


# Create the executable from sources
add_library(g9804_ldpc src/g9804_ldpc.cpp)

target_include_directories(g9804_ldpc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src 
           ${CMAKE_CURRENT_SOURCE_DIR}/../../lib/aff3ct/include/ 
           ${CMAKE_CURRENT_SOURCE_DIR}/../../lib/aff3ct/lib/MIPP/src
           ${CMAKE_CURRENT_SOURCE_DIR}/../../lib/aff3ct/lib/cli/src
           ${CMAKE_CURRENT_SOURCE_DIR}/../../lib/aff3ct/lib/rang/include
           )


# Link with the "Threads library (required to link with AFF3CT after)
set(CMAKE_THREAD_PREFER_PTHREAD ON)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# Link with AFF3CT
set (AFF3CT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../lib/aff3ct/build/lib/cmake/aff3ct-3.0.2/")
find_package(AFF3CT CONFIG 3.0.2 REQUIRED)


#add_executable(g9804_run src/g9804_run_1.cpp)
#target_link_libraries(g9804_run PRIVATE g9804_ldpc)
#target_link_libraries(g9804_run PRIVATE aff3ct::aff3ct-static-lib)


add_executable(g9804_selfcheck src/g9804_selfcheck.cpp)
target_link_libraries(g9804_selfcheck PRIVATE g9804_ldpc aff3ct::aff3ct-static-lib)
