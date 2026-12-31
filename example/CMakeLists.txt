add_executable(llm_chat llm_chat.cpp)
target_link_libraries(llm_chat PRIVATE transformers_lite)
