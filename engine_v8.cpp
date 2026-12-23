// ============================================================
//  SIBIDI v6 "Hoài Nghi" (Calibrated Doubt) - UCI chess engine
//  Triết lý: biết mình KHÔNG biết ở đâu, và dồn sức tính vào đúng chỗ đó.
//  Board : bitboard + magic, sinh nước hợp lệ, copy-make
//  Eval  : NNUE (768x4 king bucket, mirror) -> HL x2 -> 8 bucket, SCReLU; dự phòng HCE của v5
//  Search: PVS, TT 3 ô, correction history 4 bảng, "doubt", singular, LMR, Lazy SMP
//  Build : g++ -O3 -march=native -std=c++17 -pthread -o sibidi engine_v6.cpp
//  Nhanh hơn (PGO): build thêm -fprofile-generate, chạy "./sibidi bench 13", build lại -fprofile-use
// ============================================================
#include <bits/stdc++.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
using namespace std;
typedef uint64_t u64;
typedef uint16_t Move;
using Clock = chrono::steady_clock;

enum { WHITE, BLACK };
enum { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
enum { NOPC = 12 };
static const int MATE = 30000, MATE_IN = 29000, INF = 32000, NONE = 32001, MAXPLY = 128;
static const int VAL[7] = {100, 320, 330, 500, 900, 0, 0};

static inline int lsb(u64 b) { return __builtin_ctzll(b); }
static inline int popc(u64 b) { return __builtin_popcountll(b); }
static inline int pop(u64& b) { int s = lsb(b); b &= b - 1; return s; }
static inline u64 bit(int s) { return 1ULL << s; }
static inline int PC(int c, int t) { return c * 6 + t; }

// Move: from(6) to(6) flag(4). flag: 1 double, 2/3 castle, 4 capture, 5 ep, 8+ promo (|4 nếu ăn quân)
static inline Move mk(int f, int t, int fl) { return Move(f | (t << 6) | (fl << 12)); }
static inline int mFrom(Move m) { return m & 63; }
static inline int mTo(Move m) { return (m >> 6) & 63; }
static inline int mFlag(Move m) { return m >> 12; }
static inline bool isCap(Move m) { return mFlag(m) & 4; }
static inline bool isPromo(Move m) { return mFlag(m) & 8; }
static inline bool isQuiet(Move m) { return !(mFlag(m) & 12); }
static inline int promoType(Move m) { return (mFlag(m) & 3) + 1; }

// ---------------- attack tables ----------------
static u64 PAWNA[2][64], KNA[64], KGA[64], LINE[64];
struct Magic { u64 mask, mul; u64* tab; int shift; inline u64 att(u64 occ) const { return tab[((occ & mask) * mul) >> shift]; } };
static Magic BM[64], RM[64];
static u64 sliderTab[108000];
static inline u64 bAtt(int s, u64 occ) { return BM[s].att(occ); }
static inline u64 rAtt(int s, u64 occ) { return RM[s].att(occ); }

static u64 slowSlide(int s, u64 occ, const int dirs[4][2]) {
    u64 a = 0;
    for (int d = 0; d < 4; d++) {
        int f = s % 8 + dirs[d][0], r = s / 8 + dirs[d][1];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            a |= bit(r * 8 + f);
            if (occ & bit(r * 8 + f)) break;
            f += dirs[d][0]; r += dirs[d][1];
        }
    }
    return a;
}
static void initAttacks() {
    static const int BD[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}}, RD[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    auto step = [](int s, initializer_list<pair<int, int>> l) {
        u64 a = 0;
        for (auto& d : l) { int f = s % 8 + d.first, r = s / 8 + d.second; if (f >= 0 && f < 8 && r >= 0 && r < 8) a |= bit(r * 8 + f); }
        return a;
    };
    for (int s = 0; s < 64; s++) {
        PAWNA[WHITE][s] = step(s, {{-1, 1}, {1, 1}});
        PAWNA[BLACK][s] = step(s, {{-1, -1}, {1, -1}});
        KNA[s] = step(s, {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}});
        KGA[s] = step(s, {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}});
        LINE[s] = slowSlide(s, 0, BD) | slowSlide(s, 0, RD);
    }
    mt19937_64 rng(1070372);
    u64* p = sliderTab;
    static u64 occs[4096], refs[4096];
    static int epoch[4096];
    int cnt = 0;
    memset(epoch, 0, sizeof(epoch));
    for (int rook = 0; rook < 2; rook++)
        for (int s = 0; s < 64; s++) {
            Magic& m = rook ? RM[s] : BM[s];
            auto dirs = rook ? RD : BD;
            u64 edges = ((0x00000000000000FFULL | 0xFF00000000000000ULL) & ~(0xFFULL << (8 * (s / 8)))) |
                        ((0x0101010101010101ULL | 0x8080808080808080ULL) & ~(0x0101010101010101ULL << (s % 8)));
            m.mask = slowSlide(s, 0, dirs) & ~edges;
            m.shift = 64 - popc(m.mask);
            m.tab = p;
            int n = 0;
            u64 sub = 0;
            do { occs[n] = sub; refs[n] = slowSlide(s, sub, dirs); n++; sub = (sub - m.mask) & m.mask; } while (sub);
            for (int i = 0; i < n;) {
                do m.mul = rng() & rng() & rng(); while (popc((m.mask * m.mul) >> 56) < 6);
                ++cnt;
                for (i = 0; i < n; i++) {
                    unsigned idx = unsigned((occs[i] * m.mul) >> m.shift);
                    if (epoch[idx] < cnt) { epoch[idx] = cnt; m.tab[idx] = refs[i]; }
                    else if (m.tab[idx] != refs[i]) break;
                }
            }
            p += n;
        }
}

// ---------------- position ----------------
static u64 ZP[13][64], ZC[16], ZE[8], ZS;
static int CMASK[64];
struct Pos {
    u64 bb[12], occ[2], key, pawnKey, npKey[2], checkers;
    uint8_t board[64];
    int stm, castle, ep, half, pliesNull;
    u64 all() const { return occ[0] | occ[1]; }
    u64 pcs(int c, int t) const { return bb[c * 6 + t]; }
    int ksq(int c) const { return lsb(bb[c * 6 + KING]); }
    bool nonPawn(int c) const { return occ[c] & ~(pcs(c, PAWN) | pcs(c, KING)); }
    u64 attackers(int s, u64 o) const {
        return (PAWNA[BLACK][s] & bb[PC(WHITE, PAWN)]) | (PAWNA[WHITE][s] & bb[PC(BLACK, PAWN)]) |
               (KNA[s] & (bb[1] | bb[7])) | (KGA[s] & (bb[5] | bb[11])) |
               (bAtt(s, o) & (bb[2] | bb[4] | bb[8] | bb[10])) | (rAtt(s, o) & (bb[3] | bb[4] | bb[9] | bb[10]));
    }
};
struct Dirty { int n = 0; int8_t pc[4], from[4], to[4]; void add(int p, int f, int t) { pc[n] = p; from[n] = f; to[n] = t; n++; } };

static inline void toggle(Pos& p, int pc, int s) {
    int c = pc / 6, t = pc % 6;
    p.bb[pc] ^= bit(s); p.occ[c] ^= bit(s); p.key ^= ZP[pc][s];
    if (t == PAWN) p.pawnKey ^= ZP[pc][s]; else p.npKey[c] ^= ZP[pc][s];
}
static inline void putPc(Pos& p, int pc, int s) { toggle(p, pc, s); p.board[s] = pc; }
static inline void remPc(Pos& p, int pc, int s) { toggle(p, pc, s); p.board[s] = NOPC; }

static void makeMove(Pos& p, Move m, Dirty& d) {
    int us = p.stm, f = mFrom(m), t = mTo(m), fl = mFlag(m), pc = p.board[f];
    d.n = 0;
    if (p.ep >= 0) p.key ^= ZE[p.ep & 7];
    p.ep = -1; p.half++; p.pliesNull++;
    if (isCap(m)) {
        int cs = fl == 5 ? t + (us == WHITE ? -8 : 8) : t, cp = p.board[cs];
        remPc(p, cp, cs); d.add(cp, cs, -1); p.half = 0;
    }
    remPc(p, pc, f);
    int placed = isPromo(m) ? PC(us, promoType(m)) : pc;
    putPc(p, placed, t);
    if (isPromo(m)) { d.add(pc, f, -1); d.add(placed, -1, t); } else d.add(pc, f, t);
    if (pc % 6 == PAWN) {
        p.half = 0;
        if (fl == 1) {
            int e = (f + t) / 2;   // chỉ ghi ep khi thực sự có tốt ăn được (v5 sai chỗ này khi đếm lặp thế)
            if (PAWNA[us][e] & p.pcs(us ^ 1, PAWN)) { p.ep = e; p.key ^= ZE[e & 7]; }
        }
    }
    if (fl == 2 || fl == 3) {
        int rf = fl == 2 ? t + 1 : t - 2, rt = fl == 2 ? t - 1 : t + 1, rk = PC(us, ROOK);
        remPc(p, rk, rf); putPc(p, rk, rt); d.add(rk, rf, rt);
    }
    p.key ^= ZC[p.castle]; p.castle &= CMASK[f] & CMASK[t]; p.key ^= ZC[p.castle];
    p.stm ^= 1; p.key ^= ZS;
    p.checkers = p.attackers(p.ksq(p.stm), p.all()) & p.occ[us];
}
static void makeNull(Pos& p) {
    if (p.ep >= 0) p.key ^= ZE[p.ep & 7];
    p.ep = -1; p.half++; p.pliesNull = 0; p.stm ^= 1; p.key ^= ZS; p.checkers = 0;
}

// ---------------- move generation (hợp lệ) ----------------
struct MoveList { Move m[256]; int n = 0; void add(Move x) { m[n++] = x; } };

static bool legal(const Pos& p, Move m) {
    int us = p.stm, f = mFrom(m), t = mTo(m), k = p.ksq(us);
    if (!p.checkers && f != k && mFlag(m) != 5 && !(LINE[k] & bit(f))) return true;
    int cs = mFlag(m) == 5 ? t + (us == WHITE ? -8 : 8) : t;
    u64 occ = (p.all() & ~bit(f) & ~bit(cs)) | bit(t);
    return !(p.attackers(f == k ? t : k, occ) & p.occ[us ^ 1] & ~bit(cs) & ~bit(t));
}
static void genMoves(const Pos& p, MoveList& L, bool noisyOnly) {
    MoveList P;
    int us = p.stm, them = us ^ 1;
    u64 occ = p.all(), enemy = p.occ[them];
    int up = us == WHITE ? 8 : -8;
    u64 pawns = p.pcs(us, PAWN);
    while (pawns) {
        int f = pop(pawns), t = f + up, rank = f / 8;
        bool pr = rank == (us == WHITE ? 6 : 1);
        if (!(occ & bit(t))) {
            if (pr) { P.add(mk(f, t, 11)); if (!noisyOnly) for (int k = 8; k < 11; k++) P.add(mk(f, t, k)); }
            else if (!noisyOnly) {
                P.add(mk(f, t, 0));
                if (rank == (us == WHITE ? 1 : 6) && !(occ & bit(t + up))) P.add(mk(f, t + up, 1));
            }
        }
        u64 a = PAWNA[us][f] & enemy;
        while (a) { int c = pop(a); if (pr) for (int k = 15; k >= 12; k--) P.add(mk(f, c, k)); else P.add(mk(f, c, 4)); }
        if (p.ep >= 0 && (PAWNA[us][f] & bit(p.ep))) P.add(mk(f, p.ep, 5));
    }
    u64 target = noisyOnly ? enemy : ~p.occ[us];
    for (int t = KNIGHT; t <= KING; t++) {
        u64 b = p.pcs(us, t);
        while (b) {
            int f = pop(b);
            u64 a = t == KNIGHT ? KNA[f] : t == KING ? KGA[f] : t == BISHOP ? bAtt(f, occ) : t == ROOK ? rAtt(f, occ) : bAtt(f, occ) | rAtt(f, occ);
            a &= target;
            while (a) { int to = pop(a); P.add(mk(f, to, (enemy & bit(to)) ? 4 : 0)); }
        }
    }
    if (!noisyOnly && !p.checkers) {
        int base = us == WHITE ? 0 : 56, e = base + 4;
        auto safe = [&](int s) { return !(p.attackers(s, occ) & enemy); };
        if ((p.castle & (us == WHITE ? 1 : 4)) && !(occ & (bit(base + 5) | bit(base + 6))) && safe(base + 5) && safe(base + 6)) P.add(mk(e, base + 6, 2));
        if ((p.castle & (us == WHITE ? 2 : 8)) && !(occ & (bit(base + 1) | bit(base + 2) | bit(base + 3))) && safe(base + 3) && safe(base + 2)) P.add(mk(e, base + 2, 3));
    }
    for (int i = 0; i < P.n; i++) if (legal(p, P.m[i])) L.add(P.m[i]);
}

static bool seeGE(const Pos& p, Move m, int thr) {
    static const int SV[6] = {100, 320, 330, 500, 900, 20000};
    int fl = mFlag(m);
    if (fl == 2 || fl == 3 || fl == 5 || isPromo(m)) return 0 >= thr;
    int f = mFrom(m), t = mTo(m);
    int swap = (p.board[t] == NOPC ? 0 : SV[p.board[t] % 6]) - thr;
    if (swap < 0) return false;
    swap = SV[p.board[f] % 6] - swap;
    if (swap <= 0) return true;
    u64 occ = p.all() ^ bit(f) ^ (p.all() & bit(t)), att = p.attackers(t, occ);
    int stm = p.stm, res = 1;
    u64 diag = p.bb[2] | p.bb[4] | p.bb[8] | p.bb[10], orth = p.bb[3] | p.bb[4] | p.bb[9] | p.bb[10];
    while (true) {
        stm ^= 1; att &= occ;
        u64 mine = att & p.occ[stm];
        if (!mine) break;
        res ^= 1;
        int pt = PAWN; u64 b = 0;
        for (; pt <= KING; pt++) if ((b = mine & p.pcs(stm, pt))) break;
        if (pt == KING) return (att & p.occ[stm ^ 1]) ? res ^ 1 : res;
        if ((swap = SV[pt] - swap) < res) break;
        occ ^= b & -b;
        if (pt == PAWN || pt == BISHOP || pt == QUEEN) att |= bAtt(t, occ) & diag;
        if (pt == ROOK || pt == QUEEN) att |= rAtt(t, occ) & orth;
    }
    return res;
}

// ---------------- FEN ----------------
static void setFen(Pos& p, const string& fen) {
    memset(&p, 0, sizeof(p));
    memset(p.board, NOPC, sizeof(p.board));
    istringstream ss(fen);
    string pos, stm = "w", cas = "-", ep = "-"; int hm = 0;
    ss >> pos >> stm >> cas >> ep >> hm;
    int r = 7, f = 0;
    for (char c : pos) {
        if (c == '/') { r--; f = 0; }
        else if (isdigit((unsigned char)c)) f += c - '0';
        else {
            const char* q = strchr("PNBRQKpnbrqk", c);
            if (q && r >= 0 && f < 8) putPc(p, int(q - "PNBRQKpnbrqk"), r * 8 + f);
            f++;
        }
    }
    p.stm = stm == "w" ? WHITE : BLACK;
    for (char c : cas) { if (c == 'K') p.castle |= 1; if (c == 'Q') p.castle |= 2; if (c == 'k') p.castle |= 4; if (c == 'q') p.castle |= 8; }
    p.ep = -1;
    if (ep.size() == 2) {
        int e = (ep[1] - '1') * 8 + (ep[0] - 'a');
        if (e >= 0 && e < 64 && (PAWNA[p.stm ^ 1][e] & p.pcs(p.stm, PAWN))) p.ep = e;
    }
    p.half = hm;
    p.key ^= ZC[p.castle];
    if (p.ep >= 0) p.key ^= ZE[p.ep & 7];
    if (p.stm == BLACK) p.key ^= ZS;
    if (p.bb[5] && p.bb[11]) p.checkers = p.attackers(p.ksq(p.stm), p.all()) & p.occ[p.stm ^ 1];
}
static const char* START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
// thế không hợp lệ (thiếu/thừa vua, tốt ở hàng 1/8, bên không tới lượt đang bị chiếu) từng làm engine sập
static bool validPos(const Pos& p) {
    if (popc(p.bb[5]) != 1 || popc(p.bb[11]) != 1 || ((p.bb[0] | p.bb[6]) & 0xFF000000000000FFULL)) return false;
    return !(p.attackers(p.ksq(p.stm ^ 1), p.all()) & p.occ[p.stm]);
}

// ô bị phe c tấn công (dùng cho history và thứ tự nước)
struct Threats { u64 pawn, minor, rook, all; };
static Threats threatsBy(const Pos& p, int c) {
    static const u64 NA = ~0x0101010101010101ULL, NH = ~0x8080808080808080ULL;
    Threats t; u64 occ = p.all(), pw = p.pcs(c, PAWN), b;
    t.pawn = c == WHITE ? ((pw << 7) & NH) | ((pw << 9) & NA) : ((pw >> 7) & NA) | ((pw >> 9) & NH);
    t.minor = t.pawn;
    for (b = p.pcs(c, KNIGHT); b;) t.minor |= KNA[pop(b)];
    for (b = p.pcs(c, BISHOP); b;) t.minor |= bAtt(pop(b), occ);
    t.rook = t.minor;
    for (b = p.pcs(c, ROOK); b;) t.rook |= rAtt(pop(b), occ);
    t.all = t.rook | KGA[p.ksq(c)];
    for (b = p.pcs(c, QUEEN); b;) { int s = pop(b); t.all |= bAtt(s, occ) | rAtt(s, occ); }
    return t;
}

// ---------------- NNUE ----------------
#ifndef HL
#define HL 512
#endif
static const int KB = 4, TB = 4, OB = 8, QA = 255, QB = 64, SCALE = 400;
static const int NF = 768 * TB;          // đặc trưng mỗi king bucket: quân x ô x (bị tấn công, được bảo vệ)
struct Net {
    alignas(64) int16_t ftw[KB * NF * HL];
    alignas(64) int16_t ftb[HL];
    alignas(64) int16_t ow[OB][2 * HL];
    int32_t ob[OB];
};
static Net* net = nullptr;
static bool netLoaded = false, optNNUE = true;
static string netStatus = "not loaded";
// bitboard đặc trưng [quân][cờ], cờ = bị địch tấn công + 2 * được phe mình bảo vệ (không phụ thuộc góc nhìn)
struct Feats { u64 f[12][TB]; };
static void features(const Pos& p, Feats& x) {
    u64 att[2] = {threatsBy(p, WHITE).all, threatsBy(p, BLACK).all};
    for (int pc = 0; pc < 12; pc++) {
        u64 b = p.bb[pc], a = att[pc / 6 ^ 1], d = att[pc / 6];
        x.f[pc][0] = b & ~a & ~d; x.f[pc][1] = b & a & ~d; x.f[pc][2] = b & ~a & d; x.f[pc][3] = b & a & d;
    }
}
struct Acc { alignas(64) int16_t v[2][HL]; Feats fx; int key[2]; bool ok[2], fxOk; };
struct Finny { alignas(64) int16_t v[HL]; Feats x; bool init; };

static inline bool useNet() { return netLoaded && optNNUE; }
// khóa (bucket, mirror) theo vua của phe persp
static inline int kingKey(int persp, int ksq) {
    int k = ksq ^ (persp == BLACK ? 56 : 0), mir = (k & 7) >= 4;
    if (mir) k ^= 7;
    int bucket = k >= 16 ? 3 : k >= 8 ? 2 : (k & 7) >= 2 ? 1 : 0;
    return bucket * 2 + mir;
}
static inline int featIdx(int persp, int key, int pc, int flag, int s) {
    if (persp == BLACK) s ^= 56;
    if (key & 1) s ^= 7;
    return (key >> 1) * NF + flag * 768 + ((pc / 6 != persp ? 6 : 0) + pc % 6) * 64 + s;
}
// dst = src + (đặc trưng mới) - (đặc trưng mất); dst có thể trùng src
static void applyDiff(int16_t* dst, const int16_t* src, const Feats& from, const Feats& to, int c, int key) {
    const int16_t *add[64], *sub[64];
    int na = 0, ns = 0;
    for (int pc = 0; pc < 12; pc++)
        for (int fl = 0; fl < TB; fl++) {
            u64 a = to.f[pc][fl] & ~from.f[pc][fl], r = from.f[pc][fl] & ~to.f[pc][fl];
            while (a) add[na++] = net->ftw + featIdx(c, key, pc, fl, pop(a)) * HL;
            while (r) sub[ns++] = net->ftw + featIdx(c, key, pc, fl, pop(r)) * HL;
        }
#ifdef __AVX2__
    // nạp 8 thanh ghi một lần, áp mọi thay đổi rồi mới ghi: bớt một nửa số lần đọc/ghi bộ nhớ
    for (int base = 0; base < HL; base += 128) {
        __m256i r[8];
        for (int i = 0; i < 8; i++) r[i] = _mm256_load_si256((const __m256i*)(src + base + i * 16));
        for (int k = 0; k < na; k++) for (int i = 0; i < 8; i++) r[i] = _mm256_add_epi16(r[i], _mm256_loadu_si256((const __m256i*)(add[k] + base + i * 16)));
        for (int k = 0; k < ns; k++) for (int i = 0; i < 8; i++) r[i] = _mm256_sub_epi16(r[i], _mm256_loadu_si256((const __m256i*)(sub[k] + base + i * 16)));
        for (int i = 0; i < 8; i++) _mm256_store_si256((__m256i*)(dst + base + i * 16), r[i]);
    }
#else
    if (src != dst) memcpy(dst, src, HL * sizeof(int16_t));
    for (int k = 0; k < na; k++) for (int j = 0; j < HL; j++) dst[j] += add[k][j];
    for (int k = 0; k < ns; k++) for (int j = 0; j < HL; j++) dst[j] -= sub[k][j];
#endif
}
// tính lại từ đầu (tham chiếu)
static void accRefresh(Acc& a, const Pos& p, int c) {
    static const Feats EMPTY{};
    if (!a.fxOk) { features(p, a.fx); a.fxOk = true; }
    a.key[c] = kingKey(c, p.ksq(c));
    applyDiff(a.v[c], net->ftb, EMPTY, a.fx, c, a.key[c]);
    a.ok[c] = true;
}
// cập nhật lười: từ tổ tiên gần nhất cùng bucket vua, nếu không thì từ cache của bucket đó
static void accUpdate(Acc* acc, const Pos* pos, int ply, int c, Finny* cache) {
    Acc& a = acc[ply];
    if (a.ok[c]) return;
    if (!a.fxOk) { features(pos[ply], a.fx); a.fxOk = true; }
    int key = a.key[c] = kingKey(c, pos[ply].ksq(c));
    a.ok[c] = true;
    for (int i = ply - 1; i >= 0 && i >= ply - 4; i--)
        if (acc[i].ok[c]) {
            if (acc[i].key[c] == key) { applyDiff(a.v[c], acc[i].v[c], acc[i].fx, a.fx, c, key); return; }
            break;
        }
    Finny& f = cache[key];
    if (!f.init) { memcpy(f.v, net->ftb, sizeof(f.v)); memset(&f.x, 0, sizeof(f.x)); f.init = true; }
    applyDiff(f.v, f.v, f.x, a.fx, c, key);
    f.x = a.fx;
    memcpy(a.v[c], f.v, sizeof(f.v));
}
static int64_t screlu(const int16_t* v, const int16_t* w) {
#ifdef __AVX2__
    static_assert(HL % 128 == 0, "HL must be a multiple of 128");
    const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(QA);
    __m256i sum = zero;
    for (int i = 0; i < HL; i += 16) {
        __m256i x = _mm256_load_si256((const __m256i*)(v + i));
        x = _mm256_min_epi16(_mm256_max_epi16(x, zero), qa);
        __m256i xw = _mm256_mullo_epi16(x, _mm256_load_si256((const __m256i*)(w + i)));  // |w|<=127 nên không tràn
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(xw, x));
    }
    alignas(32) int32_t t[8];
    _mm256_store_si256((__m256i*)t, sum);
    int64_t s = 0; for (int i = 0; i < 8; i++) s += t[i];
    return s;
#else
    int64_t s = 0;
    for (int i = 0; i < HL; i++) { int x = min(max<int>(v[i], 0), QA); s += int64_t(x) * x * w[i]; }
    return s;
#endif
}
static int nnueOutput(const Acc& a, const Pos& p) {
    int bk = max(0, min(OB - 1, (popc(p.all()) - 2) / 4));
    int64_t s = screlu(a.v[p.stm], net->ow[bk]) + screlu(a.v[p.stm ^ 1], net->ow[bk] + HL);
    return int((s / QA + net->ob[bk]) * SCALE / (QA * QB));
}
static bool loadNet(const string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { netStatus = "file not found: " + path; return false; }
    uint32_t h[4];
    if (fread(h, 4, 4, f) != 4 || (h[0] != 0x36444253u && h[0] != 0x37444253u) || h[1] != HL || h[2] != KB || h[3] != OB) {
        netStatus = "bad header or size mismatch (need SBD6/SBD7, HL=" + to_string(HL) + ")"; fclose(f); return false;
    }
    bool old = h[0] == 0x36444253u, ok = true;
    Net* n = new Net;
    if (old) {
        for (int b = 0; b < KB && ok; b++) {
            int16_t* base = n->ftw + size_t(b) * NF * HL;
            ok = fread(base, 2, 768 * HL, f) == size_t(768 * HL);
            for (int t = 1; t < TB; t++) memcpy(base + size_t(t) * 768 * HL, base, size_t(768) * HL * 2);
        }
    } else ok = fread(n->ftw, 2, size_t(KB) * NF * HL, f) == size_t(KB) * NF * HL;
    ok = ok && fread(n->ftb, 2, HL, f) == HL && fread(n->ow, 2, OB * 2 * HL, f) == size_t(OB * 2 * HL) && fread(n->ob, 4, OB, f) == OB;
    fclose(f);
    if (ok) for (int b = 0; b < OB; b++) for (int i = 0; i < 2 * HL; i++) if (abs(n->ow[b][i]) > 127) ok = false;
    if (!ok) { netStatus = "truncated file or output weights outside +-127"; delete n; return false; }
    delete net; net = n; netLoaded = true; netStatus = "loaded " + path + (old ? " (SBD6)" : " (SBD7 threats)");
    return true;
}

// ---------------- HCE: giữ đúng eval tay của v5 (dùng khi chưa có mạng) ----------------
static const int PST[6][64] = {
    { 0,0,0,0,0,0,0,0, 50,50,50,50,50,50,50,50, 10,10,20,30,30,20,10,10, 5,5,10,25,25,10,5,5,
      0,0,0,20,20,0,0,0, 5,-5,-10,0,0,-10,-5,5, 5,10,10,-20,-20,10,10,5, 0,0,0,0,0,0,0,0 },
    { -50,-40,-30,-30,-30,-30,-40,-50, -40,-20,0,0,0,0,-20,-40, -30,0,10,15,15,10,0,-30, -30,5,15,20,20,15,5,-30,
      -30,0,15,20,20,15,0,-30, -30,5,10,15,15,10,5,-30, -40,-20,0,5,5,0,-20,-40, -50,-40,-30,-30,-30,-30,-40,-50 },
    { -20,-10,-10,-10,-10,-10,-10,-20, -10,0,0,0,0,0,0,-10, -10,0,5,10,10,5,0,-10, -10,5,5,10,10,5,5,-10,
      -10,0,10,10,10,10,0,-10, -10,10,10,10,10,10,10,-10, -10,5,0,0,0,0,5,-10, -20,-10,-10,-10,-10,-10,-10,-20 },
    { 0,0,0,0,0,0,0,0, 5,10,10,10,10,10,10,5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5,
      -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, 0,0,0,5,5,0,0,0 },
    { -20,-10,-10,-5,-5,-10,-10,-20, -10,0,0,0,0,0,0,-10, -10,0,5,5,5,5,0,-10, -5,0,5,5,5,5,0,-5,
      0,0,5,5,5,5,0,-5, -10,5,5,5,5,5,0,-10, -10,0,5,0,0,0,0,-10, -20,-10,-10,-5,-5,-10,-10,-20 },
    {0}};
static const int KMG[64] = {
    -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20, -10,-20,-20,-20,-20,-20,-20,-10, 20,20,0,0,0,0,20,20, 20,30,10,0,0,10,30,20 };
static const int KEG[64] = {
    -50,-40,-30,-20,-20,-30,-40,-50, -30,-20,-10,0,0,-10,-20,-30, -30,-10,20,30,30,20,-10,-30, -30,-10,30,40,40,30,-10,-30,
    -30,-10,30,40,40,30,-10,-30, -30,-10,20,30,30,20,-10,-30, -30,-30,0,0,0,0,-30,-30, -50,-30,-30,-30,-30,-30,-30,-50 };
static u64 PASSM[2][64];

static int handEval(const Pos& p) {
    static const int PASS[8] = {0, 5, 10, 20, 35, 60, 100, 0};
    static const u64 FA = 0x0101010101010101ULL;
    int sc[2] = {0, 0}, kmg[2], keg[2], safety[2], phase = 0, dev[2] = {0, 0};
    u64 occ = p.all();
    for (int c = 0; c < 2; c++) {
        u64 own = p.occ[c];
        for (int t = PAWN; t <= KING; t++) {
            u64 b = p.pcs(c, t);
            while (b) {
                int s = pop(b), r = s / 8, f = s % 8, idx = c == WHITE ? s ^ 56 : s, home = c == WHITE ? 0 : 7;
                if (t == KING) { kmg[c] = KMG[idx]; keg[c] = KEG[idx]; continue; }
                sc[c] += VAL[t] + PST[t][idx];
                if (t == KNIGHT) { phase++; sc[c] += (popc(KNA[s] & ~own) - 4) * 4; if (r == home && (f == 1 || f == 6)) dev[c]++; }
                else if (t == BISHOP) { phase++; sc[c] += (popc(bAtt(s, occ) & ~own) - 6) * 3; if (r == home && (f == 2 || f == 5)) dev[c]++; }
                else if (t == ROOK) { phase += 2; sc[c] += (popc(rAtt(s, occ) & ~own) - 7) * 2; if (r == (c == WHITE ? 6 : 1)) sc[c] += 15; }
                else if (t == QUEEN) { phase += 4; sc[c] += popc((bAtt(s, occ) | rAtt(s, occ)) & ~own) - 13; }
                else if (!(PASSM[c][s] & p.pcs(c ^ 1, PAWN))) sc[c] += PASS[c == WHITE ? r : 7 - r];
            }
        }
    }
    if (!(p.bb[0] | p.bb[6]) && phase <= 1) return 0;
    int ph = min(phase, 24);
    for (int c = 0; c < 2; c++) {
        u64 mine = p.pcs(c, PAWN), theirs = p.pcs(c ^ 1, PAWN);
        if (popc(p.pcs(c, BISHOP)) >= 2) sc[c] += 30;
        for (int f = 0; f < 8; f++) {
            int n = popc(mine & (FA << f));
            if (!n) continue;
            if (n > 1) sc[c] -= 12 * (n - 1);
            u64 adj = (f > 0 ? FA << (f - 1) : 0) | (f < 7 ? FA << (f + 1) : 0);
            if (!(mine & adj)) sc[c] -= 10 * n;
        }
        u64 rk = p.pcs(c, ROOK);
        for (int i = 0; i < 2 && rk; i++) { int f = pop(rk) % 8; if (!(mine & (FA << f))) sc[c] += (theirs & (FA << f)) ? 10 : 20; }
        sc[c] -= dev[c] * 8 * ph / 24;
        int ks = p.ksq(c), kf = ks % 8, kr = ks / 8, dir = c == WHITE ? 1 : -1, v = 0;
        for (int ff = max(0, kf - 1); ff <= min(7, kf + 1); ff++) {
            int r1 = kr + dir, r2 = kr + 2 * dir;
            if (r1 >= 0 && r1 < 8 && (mine & bit(r1 * 8 + ff))) v += 12;
            else if (r2 >= 0 && r2 < 8 && (mine & bit(r2 * 8 + ff))) v += 6;
            if (!(mine & (FA << ff))) v -= 14;
        }
        int home = c == WHITE ? 4 : 60;
        if (ks == home && !(p.castle & (c == WHITE ? 3 : 12))) v -= 24;
        else if (ks == home + 2 || ks == home - 2) v += 22;
        safety[c] = v;
    }
    int k0 = (kmg[0] * ph + keg[0] * (24 - ph)) / 24, k1 = (kmg[1] * ph + keg[1] * (24 - ph)) / 24;
    int s = sc[0] - sc[1] + k0 - k1 + (safety[0] - safety[1]) * ph / 24;
    int adv = sc[0] - sc[1];
    if (ph <= 10 && abs(adv) >= 250) {
        int w = adv > 0 ? WHITE : BLACK, lk = p.ksq(w ^ 1), wk = p.ksq(w);
        int cd = abs(2 * (lk % 8) - 7) + abs(2 * (lk / 8) - 7);
        int kd = abs(lk % 8 - wk % 8) + abs(lk / 8 - wk / 8);
        int bonus = 5 * cd + 4 * (14 - kd);
        s += w == WHITE ? bonus : -bonus;
    }
    return (p.stm == WHITE ? s : -s) + 10;
}
static bool insufficient(const Pos& p) {
    return !(p.bb[0] | p.bb[6] | p.bb[3] | p.bb[9] | p.bb[4] | p.bb[10]) && popc(p.bb[1] | p.bb[7] | p.bb[2] | p.bb[8]) <= 1;
}

// Tượng sai màu + chỉ còn tốt biên, vua đơn của đối phương đã tới (hoặc tới lượt và vào được) góc phong cấp: hòa.
// NNUE và HCE đều chấm thế này là thắng, nên v6 từng tự đổi quân vào nó.
static bool wrongBishop(const Pos& p) {
    static const u64 FILE_A = 0x0101010101010101ULL, FILE_H = 0x8080808080808080ULL, LIGHT = 0x55AA55AA55AA55AAULL;
    for (int c = 0; c < 2; c++) {
        u64 pw = p.pcs(c, PAWN), bs = p.pcs(c, BISHOP);
        if (!pw || !bs || p.occ[c] != (pw | bs | p.pcs(c, KING)) || popc(p.occ[c ^ 1]) != 1) continue;
        if ((pw & ~FILE_A) && (pw & ~FILE_H)) continue;
        int corner = ((pw & FILE_A) ? 0 : 7) + (c == WHITE ? 56 : 0), k = p.ksq(c ^ 1);
        if (bs & ((bit(corner) & LIGHT) ? LIGHT : ~LIGHT)) continue;             // tượng đúng màu
        u64 zone = KGA[corner] | bit(corner);
        if (zone & bit(k)) return true;
        if (p.stm != c) {   // vua thủ tới lượt: còn ô an toàn để bước vào góc (tránh hiệu ứng chân trời)
            u64 esc = KGA[k] & zone & ~p.occ[c], occ = p.all() ^ bit(k);
            while (esc) if (!(p.attackers(pop(esc), occ) & p.occ[c])) return true;
        }
    }
    return false;
}

// Tượng + Mã đối vua đơn: thắng theo lý thuyết nhưng phải dồn vua vào góc CÙNG màu tượng.
// Mạng không dẫn được đường (đấu thật: hòa 50 nước sau 100 ply), nên chấm riêng. Trả NONE nếu không phải thế này.
static int kbnk(const Pos& p) {
    if (popc(p.all()) != 4) return NONE;
    for (int c = 0; c < 2; c++) {
        if (popc(p.pcs(c, BISHOP)) != 1 || popc(p.pcs(c, KNIGHT)) != 1) continue;
        int w = p.ksq(c ^ 1), k = p.ksq(c), b = lsb(p.pcs(c, BISHOP));
        int f = w % 8, r = w / 8;
        bool dark = !((b % 8 + b / 8) & 1);
        int corner = dark ? abs(7 - f - r) : abs(f - r);                    // 7 tại đúng góc
        int edge = max(abs(2 * f - 7), abs(2 * r - 7));                     // 7 tại mép
        int near = 7 - max(abs(k % 8 - f), abs(k / 8 - r));
        int n = lsb(p.pcs(c, KNIGHT)), nd = max(abs(n % 8 - f), abs(n / 8 - r));
        int v = 2000 + 120 * corner + 30 * edge + 50 * near - 10 * nd;
        return p.stm == c ? v : -v;
    }
    return NONE;
}

// ---------------- transposition table ----------------
enum { B_UPPER = 1, B_LOWER = 2, B_EXACT = 3 };
struct TTE { uint16_t key; Move move; int16_t score, eval; uint8_t depth, gb; };
struct alignas(32) Cluster { TTE e[3]; };
static Cluster* tt = nullptr;
static size_t ttCount = 0;
static uint8_t ttGen = 0;
static int hashMB = 128;
static void ttResize(int mb) {
    free(tt);
    ttCount = (size_t(mb) << 20) / sizeof(Cluster);
    tt = (Cluster*)aligned_alloc(32, ttCount * sizeof(Cluster));
    if (!tt) { fprintf(stderr, "hash allocation failed\n"); exit(1); }
    memset((void*)tt, 0, ttCount * sizeof(Cluster));
}
static inline Cluster& cluster(u64 key) { return tt[(unsigned __int128)key * ttCount >> 64]; }
static TTE* ttProbe(u64 key, bool& hit) {
    Cluster& c = cluster(key);
    uint16_t k = uint16_t(key);
    for (TTE& e : c.e) if (e.depth && e.key == k) { hit = true; return &e; }
    hit = false;
    TTE* worst = &c.e[0];
    auto worth = [](const TTE& e) { return int(e.depth) - int((256 + ttGen - (e.gb & 0xF8)) & 0xF8); };
    for (TTE& e : c.e) if (worth(e) < worth(*worst)) worst = &e;
    return worst;
}
static void ttStore(u64 key, Move m, int score, int eval, int depth, int bound, int ply, bool pv) {
    bool hit;
    TTE* e = ttProbe(key, hit);
    if (score > MATE_IN) score += ply; else if (score < -MATE_IN) score -= ply;
    if (m || !hit) e->move = m;
    if (!hit || bound == B_EXACT || depth + 4 + 2 * pv > e->depth - 1 || (e->gb & 0xF8) != ttGen) {
        e->key = uint16_t(key); e->score = score; e->eval = eval; e->depth = depth + 1; e->gb = ttGen | (pv ? 4 : 0) | bound;
    }
}

// ---------------- search ----------------
// mọi hằng số của search ở một chỗ, chỉnh được qua UCI (cho SPSA)
#define TUNABLES(X) \
    X(RfpMul, 80, 30, 160) X(RazorMul, 250, 100, 500) X(NmpBase, 3, 2, 5) X(NmpDiv, 3, 2, 6) X(NmpEvalDiv, 200, 80, 400) \
    X(ProbcutMargin, 200, 100, 350) X(LmpBase, 3, 1, 8) X(FutBase, 120, 40, 300) X(FutMul, 110, 50, 200) X(HistPrune, 4000, 1000, 9000) \
    X(SeeQuiet, 60, 20, 150) X(SeeNoisy, 110, 40, 220) X(SeDouble, 20, 4, 60) X(LmrBase, 80, 20, 180) X(LmrDiv, 230, 150, 350) \
    X(LmrHist, 9000, 4000, 20000) X(LmrNoImp, 1024, 0, 2048) X(LmrCut, 1024, 0, 2560) X(LmrGives, 1024, 0, 2048) X(LmrKiller, 1024, 0, 2048) \
    X(LmrTtNoisy, 1024, 0, 2048) X(LmrTtPv, 1024, 0, 2048) X(LmrDoubt, 1024, 0, 2048) X(Deeper, 40, 10, 100) X(AspDelta, 18, 8, 40) \
    X(EvalHist, 10, 0, 30) X(QsFut, 150, 50, 300) X(BonusMul, 160, 80, 300) X(BonusSub, 90, 0, 300) X(BonusMax, 1800, 900, 3000)
#define DECL(n, d, lo, hi) static int n = d;
TUNABLES(DECL)
static bool optOrder = true, optSearch = true;
static int lmrT[64][64];
static void initLmr() {
    for (int d = 1; d < 64; d++) for (int m = 1; m < 64; m++) lmrT[d][m] = int(1024 * (LmrBase / 100.0 + log(d) * log(m) / (LmrDiv / 100.0)));
}
static atomic<bool> stopFlag(false);
static int optThreads = 1, optContempt = 0, optOverhead = 30;
static int optNorm = 250;   // đơn vị của mạng ứng với 100 centipawn
static bool optDoubt = true, quiet_ = false;

struct Limits { long long soft = 0, hard = 0; u64 nodes = 0; int depth = MAXPLY - 8; };
struct Stack { int eval; Move move, excluded, killer[2]; int piece; bool ttPv; };

struct Thread {
    Pos pos[MAXPLY + 2];
    Dirty dirty[MAXPLY + 2];
    Acc acc[MAXPLY + 2];
    Stack stk[MAXPLY + 6];
    int16_t mainH[2][2][2][4096], capH[12][64][6], contH[12][64][12][64];
    Threats thr[MAXPLY + 2];
    Finny finny[2][8];
    int16_t pawnC[2][16384], npC[2][2][16384], contC[2][12][64];
    vector<u64> keys;            // khóa các thế trước thế hiện tại (ván + cây)
    int rootIdx = 0, id = 0, rootDepth = 0, nmpMinPly = 0, completed = 0, score = 0, rootColor = 0;
    Move rootBest = 0, best = 0;
    atomic<u64> nodes{0};
    u64 rootNodes[4096];
    Limits lim;
    Clock::time_point t0;

    Stack& S(int ply) { return stk[ply + 4]; }
    void clear() {
        memset(mainH, 0, sizeof(mainH)); memset(capH, 0, sizeof(capH)); memset(contH, 0, sizeof(contH));
        memset(pawnC, 0, sizeof(pawnC)); memset(npC, 0, sizeof(npC)); memset(contC, 0, sizeof(contC));
    }
    long long ms() const { return chrono::duration_cast<chrono::milliseconds>(Clock::now() - t0).count(); }
    static void hist(int16_t& h, int bonus) { h += bonus - int(h) * abs(bonus) / 16384; }

    void tick() {
        u64 n = nodes.load(memory_order_relaxed) + 1;
        nodes.store(n, memory_order_relaxed);
        if (id == 0 && rootDepth > 1) {
            if (lim.nodes && n >= lim.nodes) stopFlag = true;
            if (lim.hard && !(n & 1023) && ms() >= lim.hard) stopFlag = true;
        }
    }
    int evaluate(int ply) {
        const Pos& p = pos[ply];
        if ((popc(p.all()) <= 3 && insufficient(p)) || wrongBishop(p)) return 0;
        if (int k = kbnk(p); k != NONE) return k;
        int v;
        if (useNet()) {
            for (int c = 0; c < 2; c++) accUpdate(acc, pos, ply, c, finny[c]);
            v = nnueOutput(acc[ply], p) * 100 / optNorm;    // đưa về centipawn cho đúng các biên cắt tỉa
        } else v = handEval(p);
        return max(-20000, min(20000, v));
    }
    int drawScore() const { return int(nodes.load(memory_order_relaxed) & 2) - 1; }
    int draw(int ply) const { return drawScore() + (pos[ply].stm == rootColor ? -optContempt : optContempt); }
    bool isDraw(int ply) {
        const Pos& p = pos[ply];
        if (p.half >= 100) {
            if (!p.checkers) return true;
            MoveList L; genMoves(p, L, false); return L.n > 0;
        }
        if (insufficient(p) || wrongBishop(p)) return true;
        int n = keys.size(), back = min({p.half, p.pliesNull, n}), seen = 0;
        for (int i = 4; i <= back; i += 2)
            if (keys[n - i] == p.key) {
                if (n - i >= rootIdx || ++seen == 2) return true;   // lặp trong cây: 1 lần; trước gốc: cần 3 lần
            }
        return false;
    }
    void descend(int ply, Move m) {
        keys.push_back(pos[ply].key);
        pos[ply + 1] = pos[ply];
        S(ply).move = m;
        S(ply).piece = m ? pos[ply].board[mFrom(m)] : 0;
        if (m) makeMove(pos[ply + 1], m, dirty[ply + 1]);
        else { makeNull(pos[ply + 1]); dirty[ply + 1].n = 0; }
        acc[ply + 1].ok[0] = acc[ply + 1].ok[1] = acc[ply + 1].fxOk = false;
        __builtin_prefetch(&cluster(pos[ply + 1].key));
    }
    void ascend() { keys.pop_back(); }

    // --- correction history + "doubt" ---
    int correction(int ply) {
        const Pos& p = pos[ply];
        int s = p.stm;
        int v = pawnC[s][p.pawnKey & 16383] + npC[s][0][p.npKey[0] & 16383] + npC[s][1][p.npKey[1] & 16383];
        if (S(ply - 1).move) v += contC[s][S(ply - 1).piece][mTo(S(ply - 1).move)];
        return v / (256 * 3);
    }
    void corrUpdate(int ply, int depth, int diff) {
        const Pos& p = pos[ply];
        int s = p.stm, w = min(16, depth + 1), t = max(-300, min(300, diff)) * 256;
        auto up = [&](int16_t& h) { h = int16_t(max(-25600, min(25600, (h * (256 - w) + t * w) / 256))); };
        up(pawnC[s][p.pawnKey & 16383]); up(npC[s][0][p.npKey[0] & 16383]); up(npC[s][1][p.npKey[1] & 16383]);
        if (S(ply - 1).move) up(contC[s][S(ply - 1).piece][mTo(S(ply - 1).move)]);
    }

    int victimType(const Pos& p, Move m) const { return mFlag(m) == 5 ? PAWN : p.board[mTo(m)] % 6; }
    void setThreats(int ply) { if (optOrder) thr[ply] = threatsBy(pos[ply], pos[ply].stm ^ 1); else thr[ply] = Threats{0, 0, 0, 0}; }
    int16_t& mainRef(int ply, Move m) {
        u64 th = thr[ply].all;
        return mainH[pos[ply].stm][(th >> mFrom(m)) & 1][(th >> mTo(m)) & 1][m & 4095];
    }
    int quietHist(int ply, Move m) {
        int pc = pos[ply].board[mFrom(m)], to = mTo(m), h = mainRef(ply, m);
        for (int k = 1; k <= 2; k++) if (S(ply - k).move) h += contH[S(ply - k).piece][mTo(S(ply - k).move)][pc][to];
        if (optOrder && S(ply - 4).move) h += contH[S(ply - 4).piece][mTo(S(ply - 4).move)][pc][to] / 2;
        return h;
    }
    void updateQuiet(int ply, Move m, int bonus) {
        int pc = pos[ply].board[mFrom(m)], to = mTo(m);
        hist(mainRef(ply, m), bonus);
        for (int k = 1; k <= 2; k++) if (S(ply - k).move) hist(contH[S(ply - k).piece][mTo(S(ply - k).move)][pc][to], bonus);
        if (optOrder && S(ply - 4).move) hist(contH[S(ply - 4).piece][mTo(S(ply - 4).move)][pc][to], bonus / 2);
    }
    // quân lớn đang bị quân nhỏ hơn đe dọa: ưu tiên chạy, đừng bước vào
    int threatOrder(int ply, Move m) const {
        int t = pos[ply].board[mFrom(m)] % 6;
        u64 danger = t == QUEEN ? thr[ply].rook : t == ROOK ? thr[ply].minor : (t == KNIGHT || t == BISHOP) ? thr[ply].pawn : 0;
        int b = t == QUEEN ? 16000 : t == ROOK ? 12000 : 8000;
        return ((danger >> mFrom(m)) & 1 ? b : 0) - ((danger >> mTo(m)) & 1 ? b : 0);
    }
    void scoreMoves(int ply, const MoveList& L, int* sc, Move ttMove) {
        const Pos& p = pos[ply];
        for (int i = 0; i < L.n; i++) {
            Move m = L.m[i];
            if (m == ttMove) sc[i] = 1 << 30;
            else if (!isQuiet(m)) {
                int v = isCap(m) ? victimType(p, m) : PAWN;
                int h = isCap(m) ? capH[p.board[mFrom(m)]][mTo(m)][v] : 0;
                if (isPromo(m) && promoType(m) != QUEEN) sc[i] = -(1 << 27);
                else sc[i] = (seeGE(p, m, -h / 32) ? (1 << 28) : -(1 << 28)) + (isCap(m) ? VAL[v] * 32 : 0) + h + (isPromo(m) ? 30000 : 0);
            } else if (m == S(ply).killer[0]) sc[i] = 1 << 27;
            else if (m == S(ply).killer[1]) sc[i] = (1 << 27) - 1;
            else sc[i] = quietHist(ply, m) + (optOrder ? threatOrder(ply, m) : 0);
        }
    }
    static Move pick(MoveList& L, int* sc, int i) {
        int b = i;
        for (int j = i + 1; j < L.n; j++) if (sc[j] > sc[b]) b = j;
        swap(L.m[i], L.m[b]); swap(sc[i], sc[b]);
        return L.m[i];
    }

    int qsearch(int alpha, int beta, int ply) {
        tick();
        if (stopFlag) return 0;
        Pos& p = pos[ply];
        if (isDraw(ply)) return draw(ply);
        bool inCheck = p.checkers;
        if (ply >= MAXPLY - 2) return inCheck ? 0 : evaluate(ply);
        bool pv = beta - alpha > 1, hit;
        TTE e = *ttProbe(p.key, hit);
        Move ttMove = hit ? e.move : 0;
        int ttS = hit ? e.score : NONE;
        if (ttS != NONE && ttS > MATE_IN) ttS -= ply; else if (ttS < -MATE_IN) ttS += ply;
        if (!pv && hit && p.half < 90) {
            int b = e.gb & 3;
            if (b == B_EXACT || (b == B_LOWER && ttS >= beta) || (b == B_UPPER && ttS <= alpha)) return ttS;
        }
        int raw = NONE, stand = NONE, best = -MATE + ply, alpha0 = alpha;
        bool ttPv = pv || (hit && (e.gb & 4));
        if (inCheck) setThreats(ply);
        if (!inCheck) {
            raw = hit && e.eval != NONE ? e.eval : evaluate(ply);
            stand = max(-MATE_IN + 1, min(MATE_IN - 1, raw * (200 - min(p.half, 100)) / 200 + correction(ply)));
            best = stand;
            if (best >= beta) { if (!hit) ttStore(p.key, 0, best, raw, 0, B_LOWER, ply, ttPv); return best; }
            alpha = max(alpha, best);
        }
        S(ply).eval = stand;
        MoveList L; genMoves(p, L, !inCheck);
        if (inCheck && L.n == 0) return -MATE + ply;
        int sc[256]; scoreMoves(ply, L, sc, ttMove);
        Move bestMove = 0;
        for (int i = 0; i < L.n; i++) {
            Move m = pick(L, sc, i);
            if (!inCheck) {
                if (!seeGE(p, m, 0)) continue;
                if (!isPromo(m) && stand + QsFut + VAL[victimType(p, m)] <= alpha) { best = max(best, stand + QsFut); continue; }
            } else if (best > -MATE_IN && isQuiet(m)) continue;
            descend(ply, m);
            int s = -qsearch(-beta, -alpha, ply + 1);
            ascend();
            if (stopFlag) return 0;
            if (s > best) {
                best = s;
                if (s > alpha) { alpha = s; bestMove = m; if (s >= beta) break; }
            }
        }
        ttStore(p.key, bestMove, best, raw, 0, best >= beta ? B_LOWER : best > alpha0 ? B_EXACT : B_UPPER, ply, ttPv);
        return best;
    }

    int search(int depth, int alpha, int beta, int ply, bool cutNode) {
        if (depth <= 0) return qsearch(alpha, beta, ply);
        bool root = ply == 0, pv = beta - alpha > 1;
        tick();
        if (stopFlag) return 0;
        Pos& p = pos[ply];
        bool inCheck = p.checkers;
        if (!root) {
            if (isDraw(ply)) return draw(ply);
            if (ply >= MAXPLY - 2) return inCheck ? 0 : evaluate(ply);
            alpha = max(alpha, -MATE + ply); beta = min(beta, MATE - ply - 1);
            if (alpha >= beta) return alpha;
        }
        Move excluded = S(ply).excluded;
        bool hit = false;
        TTE e{};
        if (!excluded) e = *ttProbe(p.key, hit);
        Move ttMove = root && rootBest ? rootBest : hit ? e.move : 0;
        int ttS = NONE, ttD = hit ? e.depth - 1 : -1, ttB = hit ? e.gb & 3 : 0;
        if (hit) { ttS = e.score; if (ttS > MATE_IN) ttS -= ply; else if (ttS < -MATE_IN) ttS += ply; }
        if (!pv && !excluded && hit && ttD >= depth && p.half < 90)
            if (ttB == B_EXACT || (ttB == B_LOWER && ttS >= beta) || (ttB == B_UPPER && ttS <= alpha)) return ttS;

        int raw = NONE, ev = NONE, doubt = 0;
        if (!inCheck) {
            raw = hit && e.eval != NONE ? e.eval : evaluate(ply);
            int c = correction(ply);
            ev = max(-MATE_IN + 1, min(MATE_IN - 1, raw * (200 - min(p.half, 100)) / 200 + c));
            if (optDoubt) doubt = min(abs(c), 100);   // eval tĩnh hay sai ở dạng thế này bao nhiêu?
        }
        S(ply).eval = ev;
        S(ply + 1).killer[0] = S(ply + 1).killer[1] = 0;
        bool ttPv = excluded ? S(ply).ttPv : pv || (hit && (e.gb & 4));
        S(ply).ttPv = ttPv;
        setThreats(ply);
        // nước vừa rồi của đối thủ làm eval đổi ra sao -> thưởng/phạt history của nó
        if (optOrder && !root && !inCheck && !excluded && S(ply - 1).move && isQuiet(S(ply - 1).move) && S(ply - 1).eval != NONE)
            hist(mainRef(ply - 1, S(ply - 1).move), max(-1500, min(1500, -EvalHist * (S(ply - 1).eval + ev))));
        int prev2 = S(ply - 2).eval != NONE ? S(ply - 2).eval : S(ply - 4).eval;
        bool improving = !inCheck && prev2 != NONE && ev > prev2;
        int est = ev;
        if (hit && !inCheck && (ttB & (ttS > ev ? B_LOWER : B_UPPER))) est = ttS;

        if (!pv && !inCheck && !excluded && abs(beta) < MATE_IN) {
            if (depth <= 8 && est - RfpMul * (depth - improving) - doubt >= beta && est < MATE_IN) return (est + beta) / 2;
            if (depth <= 3 && est + RazorMul * depth + doubt <= alpha) {
                int q = qsearch(alpha, beta, ply);
                if (q <= alpha) return q;
            }
            if (cutNode && depth >= 3 && est >= beta && ev >= beta - 20 && S(ply - 1).move && p.nonPawn(p.stm) && ply >= nmpMinPly) {
                int R = NmpBase + depth / NmpDiv + min(3, (est - beta) / NmpEvalDiv);
                descend(ply, 0);
                int s = -search(depth - R, -beta, -beta + 1, ply + 1, false);
                ascend();
                if (stopFlag) return 0;
                if (s >= beta) {
                    if (s > MATE_IN) s = beta;
                    if (nmpMinPly || depth < 12) return s;
                    nmpMinPly = ply + 3 * (depth - R) / 4 + 1;   // kiểm chứng zugzwang
                    int v = search(depth - R, beta - 1, beta, ply, false);
                    nmpMinPly = 0;
                    if (v >= beta) return s;
                }
            }
            int pcB = beta + ProbcutMargin;
            if (depth >= 5 && !(hit && ttD >= depth - 3 && ttS < pcB)) {
                MoveList L; genMoves(p, L, true);
                int sc[256]; scoreMoves(ply, L, sc, ttMove);
                for (int i = 0; i < L.n; i++) {
                    Move m = pick(L, sc, i);
                    if (!seeGE(p, m, pcB - ev)) continue;
                    descend(ply, m);
                    int s = -qsearch(-pcB, -pcB + 1, ply + 1);
                    if (s >= pcB) s = -search(depth - 4, -pcB, -pcB + 1, ply + 1, !cutNode);
                    ascend();
                    if (stopFlag) return 0;
                    if (s >= pcB) { ttStore(p.key, m, s, raw, depth - 3, B_LOWER, ply, ttPv); return s - ProbcutMargin; }
                }
            }
        }
        if ((pv || cutNode) && depth >= 4 && !ttMove) depth--;

        MoveList L; genMoves(p, L, false);
        if (L.n == 0) return excluded ? alpha : inCheck ? -MATE + ply : draw(ply);
        int sc[256]; scoreMoves(ply, L, sc, ttMove);
        Move quiets[64], caps[32], bestMove = 0;
        int nq = 0, nc = 0, best = -INF, count = 0, alpha0 = alpha;
        bool skipQuiets = false, ttNoisy = ttMove && !isQuiet(ttMove);

        for (int i = 0; i < L.n; i++) {
            Move m = pick(L, sc, i);
            if (m == excluded) continue;
            bool quiet = isQuiet(m);
            if (quiet && skipQuiets) continue;
            int h = quiet ? quietHist(ply, m) : 0;
            if (!root && best > -MATE_IN && p.nonPawn(p.stm)) {
                // độ sâu mà nước này thực sự sẽ được tìm (sau LMR) quyết định biên cắt
                int lmrD = optSearch ? max(0, depth - 1 - lmrT[min(depth, 63)][min(count + 1, 63)] / 1024) : depth;
                if (quiet) {
                    if (!pv && count >= (LmpBase + depth * depth) / (improving ? 1 : 2)) { skipQuiets = true; continue; }
                    if (!pv && !inCheck && lmrD <= (optSearch ? 8 : 6) && ev + FutBase + FutMul * lmrD + doubt <= alpha) { skipQuiets = true; continue; }
                    if (!pv && lmrD <= 4 && h < -HistPrune * depth) continue;
                }
                if (depth <= 8 && !seeGE(p, m, quiet ? -SeeQuiet * max(1, lmrD) : -SeeNoisy * depth)) continue;
            }
            count++;
            int ext = 0;
            if (!root && m == ttMove && !excluded && depth >= 7 && ttD >= depth - 3 && (ttB & B_LOWER) && abs(ttS) < MATE_IN && ply < 2 * rootDepth) {
                int sB = ttS - 2 * depth;
                S(ply).excluded = m;
                int v = search((depth - 1) / 2, sB - 1, sB, ply, cutNode);
                S(ply).excluded = 0;
                S(ply).eval = ev;
                if (stopFlag) return 0;
                if (v < sB) ext = 1 + (!pv && v < sB - SeDouble);
                else if (sB >= beta) return sB;                 // multi-cut
                else if (ttS >= beta) ext = -2;
                else if (cutNode) ext = -1;
            }
            u64 before = nodes.load(memory_order_relaxed);
            descend(ply, m);
            bool gives = pos[ply + 1].checkers;
            if (gives && !ext && ply < 2 * rootDepth && seeGE(p, m, 0)) ext = 1;
            int nd = depth - 1 + ext, s = 0;
            if (depth >= 3 && count > 1 + root && (quiet || !pv)) {
                int r = lmrT[min(depth, 63)][min(count, 63)];       // đơn vị 1/1024 ply
                if (!quiet) r /= 2;
                else { r -= h * 1024 / LmrHist; r += ttNoisy * LmrTtNoisy; }
                r += !improving * LmrNoImp; r -= pv * 1024; r += cutNode * LmrCut; r -= gives * LmrGives;
                if (optSearch) r -= ttPv * LmrTtPv;
                if (m == S(ply).killer[0] || m == S(ply).killer[1]) r -= LmrKiller;
                if (doubt > 40) r -= LmrDoubt;                  // không chắc thì cắt ít đi
                r = max(0, min(r / 1024, nd - 1));
                s = -search(nd - r, -alpha - 1, -alpha, ply + 1, true);
                if (s > alpha && r > 0) {
                    int nd2 = nd;
                    if (optSearch) nd2 += (s > best + Deeper + 2 * nd) - (s < best + nd);   // tìm lại sâu hơn / nông hơn
                    if (nd2 > nd - r) s = -search(nd2, -alpha - 1, -alpha, ply + 1, !cutNode);
                }
            } else if (!pv || count > 1) s = -search(nd, -alpha - 1, -alpha, ply + 1, !cutNode);
            if (pv && (count == 1 || s > alpha)) s = -search(nd, -beta, -alpha, ply + 1, false);
            ascend();
            if (root) rootNodes[m & 4095] += nodes.load(memory_order_relaxed) - before;
            if (stopFlag) return 0;
            if (s > best) {
                best = s;
                if (s > alpha) {
                    bestMove = m; alpha = s;
                    if (root) rootBest = m;
                    if (s >= beta) break;
                }
            }
            if (m != bestMove) {
                if (quiet && nq < 64) quiets[nq++] = m;
                else if (!quiet && nc < 32) caps[nc++] = m;
            }
        }
        if (count == 0) return alpha;
        if (best >= beta) {
            int bonus = min(BonusMax, BonusMul * depth - BonusSub);
            if (isQuiet(bestMove)) {
                if (S(ply).killer[0] != bestMove) { S(ply).killer[1] = S(ply).killer[0]; S(ply).killer[0] = bestMove; }
                updateQuiet(ply, bestMove, bonus);
                for (int i = 0; i < nq; i++) updateQuiet(ply, quiets[i], -bonus);
            } else if (isCap(bestMove)) hist(capH[p.board[mFrom(bestMove)]][mTo(bestMove)][victimType(p, bestMove)], bonus);
            for (int i = 0; i < nc; i++) if (isCap(caps[i])) hist(capH[p.board[mFrom(caps[i])]][mTo(caps[i])][victimType(p, caps[i])], -bonus);
        }
        if (!excluded) {
            int bound = best >= beta ? B_LOWER : best > alpha0 ? B_EXACT : B_UPPER;
            // không nước nào vượt alpha: nước của đối thủ ngay trước đó là nước hay
            if (optOrder && bound == B_UPPER && !root && S(ply - 1).move && isQuiet(S(ply - 1).move))
                updateQuiet(ply - 1, S(ply - 1).move, min(BonusMax, BonusMul * depth - BonusSub));
            ttStore(p.key, bestMove, best, raw, depth, bound, ply, ttPv);
            if (!inCheck && abs(best) < MATE_IN && (!bestMove || isQuiet(bestMove)) &&
                !(bound == B_LOWER && best <= ev) && !(bound == B_UPPER && best >= ev))
                corrUpdate(ply, depth, best - raw * (200 - min(p.half, 100)) / 200);
        }
        return best;
    }

    void iterate();
};

static vector<unique_ptr<Thread>> threads;
static string moveStr(Move m) {
    if (!m) return "0000";
    string s = {char('a' + mFrom(m) % 8), char('1' + mFrom(m) / 8), char('a' + mTo(m) % 8), char('1' + mTo(m) / 8)};
    if (isPromo(m)) s += "nbrq"[mFlag(m) & 3];
    return s;
}
static u64 totalNodes() { u64 n = 0; for (auto& t : threads) n += t->nodes.load(memory_order_relaxed); return n; }
static string pvString(Thread& t, int maxLen) {
    Pos p = t.pos[0];
    string out = moveStr(t.best);
    Dirty d;
    makeMove(p, t.best, d);
    for (int i = 1; i < maxLen; i++) {
        bool hit; TTE e = *ttProbe(p.key, hit);
        if (!hit || !e.move) break;
        MoveList L; genMoves(p, L, false);
        if (find(L.m, L.m + L.n, e.move) == L.m + L.n) break;
        out += " " + moveStr(e.move);
        makeMove(p, e.move, d);
    }
    return out;
}

void Thread::iterate() {
    for (int i = 0; i < MAXPLY + 6; i++) stk[i] = Stack{NONE, 0, 0, {0, 0}, 0, false};
    for (auto& side : finny) for (auto& f : side) f.init = false;   // mạng có thể đã đổi
    memset(rootNodes, 0, sizeof(rootNodes));
    rootBest = best = 0; completed = 0; score = 0; nmpMinPly = 0;
    rootColor = pos[0].stm;
    acc[0].ok[0] = acc[0].ok[1] = acc[0].fxOk = false;
    if (useNet()) { accRefresh(acc[0], pos[0], 0); accRefresh(acc[0], pos[0], 1); }
    MoveList L; genMoves(pos[0], L, false);
    if (!L.n) return;
    int stable = 0;
    for (int d = 1; d <= lim.depth && !stopFlag; d++) {
        rootDepth = d;
        int delta = AspDelta, alpha = -INF, beta = INF, depth = d, s;
        if (d >= 5) { alpha = max(-INF, score - delta); beta = min(INF, score + delta); }
        while (true) {
            s = search(depth, alpha, beta, 0, false);
            if (stopFlag) break;
            if (s <= alpha) { beta = (alpha + beta) / 2; alpha = max(-INF, s - delta); depth = d; }
            else if (s >= beta) { beta = min(INF, s + delta); depth = max(1, depth - 1); }
            else break;
            delta += delta / 2 + 4;
        }
        if (stopFlag && completed) break;
        if (stopFlag) { best = rootBest; break; }
        int lastScore = score;
        stable = rootBest == best ? stable + 1 : 0;
        best = rootBest; score = s; completed = d;
        if (id != 0) continue;
        long long t = ms();
        if (!quiet_) {
            u64 n = totalNodes();
            string sc = abs(s) > MATE_IN ? "mate " + to_string(s > 0 ? (MATE - s + 1) / 2 : -(MATE + s + 1) / 2) : "cp " + to_string(s);
            printf("info depth %d score %s nodes %llu nps %llu time %lld pv %s\n", d, sc.c_str(), (unsigned long long)n,
                   (unsigned long long)(n * 1000 / max<long long>(1, t)), t, pvString(*this, d).c_str());
            fflush(stdout);
        }
        if (lim.soft && d >= 4) {
            double eff = double(rootNodes[best & 4095]) / max<u64>(1, nodes.load(memory_order_relaxed));
            double f = (1.5 - eff) * (1.25 - 0.07 * min(stable, 6));           // nước chưa rõ ràng: nghĩ thêm
            f *= max(0.85, min(1.5, 1.0 + (lastScore - s) / 100.0));           // điểm đang tụt: nghĩ thêm
            if (t >= lim.soft * f) break;
        }
    }
    if (!best) best = rootBest ? rootBest : L.m[0];
}

static Move searchRoot(const Pos& root, const vector<u64>& history, const Limits& lim) {
    while ((int)threads.size() < optThreads) { threads.emplace_back(new Thread); threads.back()->clear(); }
    threads.resize(optThreads);
    ttGen += 8;
    auto t0 = Clock::now();
    for (int i = 0; i < optThreads; i++) {
        Thread& t = *threads[i];
        t.id = i; t.pos[0] = root; t.keys = history; t.keys.reserve(history.size() + MAXPLY + 8);
        t.rootIdx = history.size(); t.nodes = 0; t.rootDepth = 0; t.lim = lim; t.t0 = t0;
        if (i) { t.lim = Limits{}; }
    }
    vector<thread> helpers;
    for (int i = 1; i < optThreads; i++) helpers.emplace_back([i] { threads[i]->iterate(); });
    threads[0]->iterate();
    stopFlag = true;
    for (auto& h : helpers) h.join();
    return threads[0]->best;
}

// ---------------- sách khai cuộc (giữ nguyên của v5) ----------------
static const char* BOOK_LINES[] = {
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8 g1f3 h7h6 g5h4 b7b6",
    "d2d4 g8f6 c2c4 e7e6 b1c3 d7d5 c1g5 f8e7 e2e3 e8g8 g1f3 h7h6 g5h4 b7b6",
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5 g1f3 c7c5 e1g1 b8c6",
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4 a2a4 c8f5 e2e3 e7e6 f1c4 f8b4 e1g1 b8d7",
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8 f1e2 e7e5 e1g1 b8c6 d4d5 c6e7",
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6 g2g3 c8b7 f1g2 f8e7 e1g1 e8g8 b1c3 f6e4",
    "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6 g1f3 f8e7 e1g1 e8g8 c2c4 d7d6",
    "d2d4 g8f6 g1f3 e7e6 c1g5 h7h6 g5h4 d7d5 e2e3 f8e7 b1d2 e8g8 f1d3 b7b6",
    "d2d4 d7d5 c1f4 g8f6 e2e3 e7e6 g1f3 f8d6 f4g3 e8g8 f1d3 c7c5 c2c3 b8c6 b1d2 d8c7",
    "d2d4 d7d5 g1f3 g8f6 c2c4 e7e6 g2g3 f8e7 f1g2 e8g8 e1g1 d5c4 d1c2 a7a6",
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6 e1g1 e8g8 f1e1 a7a6 c4b3 c5a7",
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8",
    "e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4 d2d4 e4d6 b5c6 d7c6 d4e5 d6f5 d1d8 e8d8",
    "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 c2c3 d7d6 e1g1 e8g8 f1e1 a7a6",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 f1e2 e7e5 d4b3 f8e7 e1g1 e8g8",
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5 e4g3 f5g6 h2h4 h7h6 g1f3 b8d7 h4h5 g6h7 f1d3 h7d3 d1d3 e7e6",
    "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5 g1f3 e7e6 f1e2 c6c5 e1g1 b8c6",
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 c1g5 f8e7 e4e5 f6d7 g5e7 d8e7 f2f4 e8g8 g1f3 c7c5",
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 d7d5 c4d5 f6d5 f1g2 d5b6 e1g1 f8e7",
    "c2c4 g8f6 b1c3 e7e6 g1f3 d7d5 d2d4 f8e7 c1g5 e8g8 e2e3 h7h6 g5h4 b7b6",
    "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6 e1g1 f8e7 d2d3 e8g8 b1d2 c7c5 e2e4 b8c6",
    "g1f3 g8f6 c2c4 e7e6 b1c3 d7d5 d2d4 f8e7 c1g5 e8g8 e2e3 h7h6 g5h4 b7b6",
};

// ---------------- UCI ----------------
static Move parseMove(const Pos& p, const string& s) {
    MoveList L; genMoves(p, L, false);
    for (int i = 0; i < L.n; i++) if (moveStr(L.m[i]) == s) return L.m[i];
    return 0;
}
static u64 perft(const Pos& p, int d) {
    MoveList L; genMoves(p, L, false);
    if (d <= 1) return d ? L.n : 1;
    u64 n = 0; Dirty dd;
    for (int i = 0; i < L.n; i++) { Pos q = p; makeMove(q, L.m[i], dd); n += perft(q, d - 1); }
    return n;
}
// kiểm tra accumulator cập nhật lười == tính lại từ đầu
static void nnueTest() {
    if (!useNet()) { printf("nnuetest: NNUE chua nap\n"); return; }
    unique_ptr<Thread> t(new Thread); t->clear();
    mt19937 g(5);
    static Acc ref;
    for (int game = 0; game < 300; game++) {
        setFen(t->pos[0], START); t->keys.clear();
        for (auto& side : t->finny) for (auto& f : side) f.init = false;
        t->acc[0].ok[0] = t->acc[0].ok[1] = t->acc[0].fxOk = false;
        accRefresh(t->acc[0], t->pos[0], 0); accRefresh(t->acc[0], t->pos[0], 1);
        for (int ply = 0; ply < MAXPLY - 4; ply++) {
            MoveList L; genMoves(t->pos[ply], L, false);
            if (!L.n) break;
            t->descend(ply, L.m[g() % L.n]);
            if (g() % 3 && ply < MAXPLY - 5) continue;     // bỏ qua vài ply để thử cập nhật lười nhiều bước
            for (int c = 0; c < 2; c++) {
                accUpdate(t->acc, t->pos, ply + 1, c, t->finny[c]);
                ref.fxOk = false; accRefresh(ref, t->pos[ply + 1], c);
                if (memcmp(ref.v[c], t->acc[ply + 1].v[c], sizeof(ref.v[c]))) { printf("nnuetest FAIL game %d ply %d\n", game, ply); return; }
            }
        }
    }
    printf("nnuetest ok\n");
}

static void init() {
    initAttacks();
    mt19937_64 g(88172645463325252ULL);
    for (int i = 0; i < 12; i++) for (int j = 0; j < 64; j++) ZP[i][j] = g();
    for (int i = 0; i < 16; i++) ZC[i] = i ? g() : 0;
    for (int i = 0; i < 8; i++) ZE[i] = g();
    ZS = g();
    for (int i = 0; i < 64; i++) CMASK[i] = 15;
    CMASK[0] = 13; CMASK[4] = 12; CMASK[7] = 14; CMASK[56] = 7; CMASK[60] = 3; CMASK[63] = 11;
    for (int s = 0; s < 64; s++) {
        for (int ss = 0; ss < 64; ss++) {
            if (abs(ss % 8 - s % 8) > 1) continue;
            if (ss / 8 > s / 8) PASSM[WHITE][s] |= bit(ss);
            if (ss / 8 < s / 8) PASSM[BLACK][s] |= bit(ss);
        }
    }
    initLmr();
}

int main(int argc, char** argv) {
    init();
    ttResize(hashMB);
    loadNet("sibidi.nnue");
    static Pos root; setFen(root, START);
    vector<u64> history;
    vector<string> gameMoves;
    bool fromStart = true, optBook = true;
    mt19937 rng((unsigned)Clock::now().time_since_epoch().count());
    thread worker;
    auto stopSearch = [&] { stopFlag = true; if (worker.joinable()) worker.join(); };

    auto bench = [&](int depth) {
        static const char* F[] = {START,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "r1bqk2r/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w kq - 0 8"};
        u64 total = 0; auto t = Clock::now(); quiet_ = true;
        for (const char* f : F) {
            Pos p; setFen(p, f);
            for (auto& th : threads) th->clear();
            ttResize(hashMB); stopFlag = false;
            Limits l; l.depth = depth;
            searchRoot(p, {}, l);
            total += totalNodes();
        }
        quiet_ = false;
        double s = chrono::duration<double>(Clock::now() - t).count();
        printf("bench nodes %llu time %.2f nps %.0f\n", (unsigned long long)total, s, total / s);
    };

    if (argc > 1 && string(argv[1]) == "bench") { bench(argc > 2 ? atoi(argv[2]) : 12); return 0; }

    string line;
    while (getline(cin, line)) {
        istringstream ss(line);
        string cmd, tok;
        ss >> cmd;
        if (cmd == "uci") {
            printf("id name Puffy Puffer 8.0\nid author Claude + ban\n"
                   "option name Hash type spin default 128 min 1 max 65536\n"
                   "option name Threads type spin default 1 min 1 max 256\n"
                   "option name EvalFile type string default sibidi.nnue\n"
                   "option name UseNNUE type check default true\n"
                   "option name OwnBook type check default true\n"
                   "option name Doubt type check default true\n"
                   "option name Contempt type spin default 0 min -100 max 100\n"
                   "option name EvalNorm type spin default %d min 50 max 1000\n"
                   "option name MoveOverhead type spin default 30 min 0 max 5000\n"
                   "info string NNUE %s\n", optNorm, netStatus.c_str());
            printf("option name NewOrder type check default true\noption name NewSearch type check default true\n");
#define SHOW(n, d, lo, hi) printf("option name " #n " type spin default %d min %d max %d\n", d, lo, hi);
            TUNABLES(SHOW)
            printf("uciok\n");
        } else if (cmd == "isready") printf("readyok\n");
        else if (cmd == "ucinewgame") {
            stopSearch(); ttResize(hashMB);
            for (auto& t : threads) t->clear();
        } else if (cmd == "setoption") {
            stopSearch();
            string name, val;
            ss >> tok;
            while (ss >> tok && tok != "value") name += tok;
            getline(ss >> ws, val);
            for (auto& c : name) c = tolower((unsigned char)c);
            bool on = val == "true";
            if (name == "hash") ttResize(hashMB = max(1, atoi(val.c_str())));
            else if (name == "threads") optThreads = max(1, min(256, atoi(val.c_str())));
            else if (name == "evalfile") { loadNet(val); printf("info string NNUE %s\n", netStatus.c_str()); ttResize(hashMB); }
            else if (name == "usennue") optNNUE = on;
            else if (name == "ownbook") optBook = on;
            else if (name == "doubt") optDoubt = on;
            else if (name == "neworder") optOrder = on;
            else if (name == "newsearch") optSearch = on;
#define SET(n, d, lo, hi) else if (string lower = #n; [&] { for (auto& c : lower) c = tolower((unsigned char)c); return name == lower; }()) { n = max(lo, min(hi, atoi(val.c_str()))); initLmr(); }
            TUNABLES(SET)
            else if (name == "contempt") optContempt = atoi(val.c_str());
            else if (name == "evalnorm") { optNorm = max(50, min(1000, atoi(val.c_str()))); ttResize(hashMB); }
            else if (name == "moveoverhead") optOverhead = atoi(val.c_str());
        } else if (cmd == "position") {
            stopSearch();
            history.clear(); gameMoves.clear(); fromStart = false;
            ss >> tok;
            if (tok == "startpos") { setFen(root, START); fromStart = true; ss >> tok; }
            else if (tok == "fen") {
                string fen;
                while (ss >> tok && tok != "moves") fen += tok + " ";
                Pos p; setFen(p, fen);
                if (validPos(p)) root = p;
                else { printf("info string illegal position\n"); fflush(stdout); continue; }
            }
            if (tok == "moves") {
                Dirty d;
                while (ss >> tok) {
                    Move m = parseMove(root, tok);
                    if (!m) { printf("info string illegal move %s\n", tok.c_str()); break; }
                    history.push_back(root.key); gameMoves.push_back(tok);
                    makeMove(root, m, d);
                }
            }
        } else if (cmd == "go") {
            stopSearch();
            long long wt = -1, bt = -1, wi = 0, bi = 0, mt = -1, mtg = 0;
            Limits l; bool inf = false;                       // infinite: bỏ qua đồng hồ
            while (ss >> tok) {
                if (tok == "wtime") ss >> wt; else if (tok == "btime") ss >> bt;
                else if (tok == "winc") ss >> wi; else if (tok == "binc") ss >> bi;
                else if (tok == "movetime") ss >> mt; else if (tok == "movestogo") ss >> mtg;
                else if (tok == "depth") { ss >> l.depth; l.depth = min(l.depth, MAXPLY - 8); }
                else if (tok == "nodes") ss >> l.nodes;
                else if (tok == "infinite") inf = true;
            }
            long long mine = root.stm == WHITE ? wt : bt, inc = root.stm == WHITE ? wi : bi;
            if (mt > 0) l.hard = max(1LL, mt - optOverhead);                 // movetime: dùng TRỌN thời gian
            else if (!inf && (wt >= 0 || bt >= 0)) {
                long long avail = max(1LL, mine - optOverhead);
                long long base = avail / (mtg > 0 ? min(mtg, 40LL) : 22) + inc * 3 / 4;
                l.soft = max(1LL, min(base * 7 / 10, avail / 2));
                l.hard = max(1LL, min(base * 3, avail * 6 / 10));
            }
            if (optBook && fromStart && (mt > 0 || mine >= 0) && gameMoves.size() < 24) {
                vector<Move> cands;
                for (const char* bl : BOOK_LINES) {
                    istringstream is(bl); string w; size_t i = 0;
                    while (i < gameMoves.size() && is >> w && w == gameMoves[i]) i++;
                    if (i == gameMoves.size() && is >> w) if (Move m = parseMove(root, w)) cands.push_back(m);
                }
                if (!cands.empty()) { printf("info string book\nbestmove %s\n", moveStr(cands[rng() % cands.size()]).c_str()); fflush(stdout); continue; }
            }
            stopFlag = false;
            worker = thread([l, history] {
                Move m = searchRoot(root, history, l);
                printf("bestmove %s\n", moveStr(m).c_str()); fflush(stdout);
            });
        } else if (cmd == "stop") stopSearch();
        else if (cmd == "quit") break;
        else if (cmd == "status") {
            stopSearch();
            MoveList L; genMoves(root, L, false);
            int rep = count(history.begin(), history.end(), root.key);
            const char* s = !L.n ? (root.checkers ? "checkmate" : "stalemate") : insufficient(root) ? "insufficient" :
                            root.half >= 100 ? "fifty" : rep >= 2 ? "threefold" : "ongoing";
            printf("status %s\n", s);
        } else if (cmd == "eval") {
            stopSearch();
            if (useNet()) { Acc a; a.fxOk = false; accRefresh(a, root, 0); accRefresh(a, root, 1); printf("eval %d\n", nnueOutput(a, root) * 100 / optNorm); }
            else printf("eval %d\n", handEval(root));
        } else if (cmd == "perft") {
            int d = 1; ss >> d;
            auto t = Clock::now();
            u64 n = perft(root, d);
            double s = chrono::duration<double>(Clock::now() - t).count();
            printf("perft %d = %llu (%.2fs, %.1f Mnps)\n", d, (unsigned long long)n, s, n / s / 1e6);
        } else if (cmd == "bench") { stopSearch(); int d = 12; ss >> d; bench(d); }
        else if (cmd == "moves") {
            MoveList L; genMoves(root, L, false);
            printf("moves");
            for (int i = 0; i < L.n; i++) printf(" %s", moveStr(L.m[i]).c_str());
            printf("\n");
        }
        else if (cmd == "nnuetest") { stopSearch(); nnueTest(); }
        fflush(stdout);
    }
    stopSearch();
    return 0;
}