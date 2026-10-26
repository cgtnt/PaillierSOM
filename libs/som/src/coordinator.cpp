#include "../include/som/coordinator.h"

#include <thread>

RequestStatus request_util::retry(std::function<RequestStatus()> f, std::chrono::milliseconds delay, size_t max_tries,
                                  std::function<bool(RequestStatus)> success_condition)
{
    RequestStatus res;

    for (size_t tries = 0; tries < max_tries; ++tries)
    {
        try
        {
            res = f();

            if (success_condition(res))
                break;
        }
        catch (const std::runtime_error &e)
        {
            if (tries == max_tries - 1)
                throw;
        }

        std::this_thread::sleep_for(delay);
    }

    return res;
}
