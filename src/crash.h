#pragma once
#ifndef CATA_SRC_CRASH_H
#define CATA_SRC_CRASH_H

// Initialize crash handlers for windows
void init_crash_handlers();
// Managed AI processes must fail with a log, never wait on an OS dialog.
void set_noninteractive_crash_reporting( bool enabled ) noexcept;

#endif // CATA_SRC_CRASH_H
