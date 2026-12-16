#pragma once
#include <cstdint>

// Send and recv WRs share one CQ, and bit 63 of a wr_id marks a recv WR. A send
// wr_id is the message seq in the low 32 bits; with congestion control the TSC
// id sits above it, so it has 31 bits.
inline constexpr uint64_t kRecvWrIdMask = 1ull << 63;
inline constexpr uint32_t kTscIdMask = 0x7fffffffu;
// A raw batch is one message per QP. Its last WR carries the plain seq and
// completes the message; this bit marks the others, which report only an error.
// Raw batches need congestion control off, so the bit is never a TSC id's.
inline constexpr uint64_t kBatchMemberWrIdMask = 1ull << 62;

inline uint64_t pack_send_wr_id(uint32_t tsc_id, uint32_t msg_seq) {
  return (static_cast<uint64_t>(tsc_id & kTscIdMask) << 32) | msg_seq;
}
inline uint32_t wr_id_msg_seq(uint64_t wr_id) {
  return static_cast<uint32_t>(wr_id);
}
inline uint32_t wr_id_tsc_id(uint64_t wr_id) {
  return static_cast<uint32_t>(wr_id >> 32);
}
