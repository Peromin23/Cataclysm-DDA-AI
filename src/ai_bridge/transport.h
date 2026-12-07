#pragma once
#include <atomic>
#include <cstdint>
#include <future>
#include <string>
#include <thread>

namespace cdda_ai
{
class bridge;

// Owns the ZeroMQ socket and context exclusively on its worker thread.
// Construction waits for bind success; destruction joins the worker.
class transport
{
    public:
        transport( bridge &mailbox, std::uint16_t port, std::string token );
        ~transport();
        transport( const transport & ) = delete;
        transport &operator=( const transport & ) = delete;

    private:
        void run( std::uint16_t port, const std::string &token,
                  std::promise<std::string> startup );
        bridge &mailbox_;
        std::atomic<bool> stop_{false};
        std::thread worker_;
};
}
