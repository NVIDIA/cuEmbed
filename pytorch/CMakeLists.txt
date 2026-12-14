find_package(Python REQUIRED COMPONENTS Interpreter Development)

set(TORCH_CUDA_ARCH_LIST "8.0;9.0;10.0" CACHE STRING "List of target GPU architectures")

message(STATUS "add `python -c 'import torch;print(torch.utils.cmake_prefix_path)'` to CMAKE_PREFIX_PATH")
find_package(Torch REQUIRED)

add_library(cuembed_pyt SHARED cuembed_embedding.cu)
target_link_libraries(cuembed_pyt PRIVATE ${TORCH_LIBRARIES} Python::Python cuembed_hdrs)

# Python tests (ctest): tests/pytorch/test_*.py against this build's library.
if (BUILD_TESTS)
    file(GLOB pytorch_tests "${CMAKE_SOURCE_DIR}/tests/pytorch/test_*.py")
    foreach(test_file ${pytorch_tests})
        get_filename_component(test_name ${test_file} NAME_WE)
        add_test(NAME pytorch_${test_name}
                 COMMAND ${Python_EXECUTABLE} ${test_file})
        set_tests_properties(pytorch_${test_name} PROPERTIES ENVIRONMENT
            "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR};CUEMBED_PYT_LIB=$<TARGET_FILE:cuembed_pyt>")
    endforeach()
endif()
