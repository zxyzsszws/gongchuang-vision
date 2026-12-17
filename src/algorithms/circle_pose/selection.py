"""Candidate triple selection for the three-circle pattern."""
import math
from itertools import combinations


def _fmt_target(t):
    return "(%.1f, %.1f) r=%.1f n=%d" % (t.center[0], t.center[1],
                                        t.radius_px, t.ring_count)


def _select_triple(cands, spacing_px, spacing_tol, collinear_tol_px):
    """从候选里挑一组「共线且相邻间距都等于 spacing_px」的三圆。

    返回 ``(best, rejected)``：``best`` 是 ``(a, mid, b, score)`` 或 ``None``；
    ``rejected`` 是每个被淘汰组合的 ``(三项, 原因)``，只给过程展示用。
    """
    best = None
    rejected = []
    for trio in combinations(cands, 3):
        pts = [t.center for t in trio]
        # 中间圆 = 到另外两个距离最接近的那一个
        d = [[math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
              for j in range(3)] for i in range(3)]
        mid_i = min(range(3), key=lambda i: abs(d[i][(i + 1) % 3]
                                                - d[i][(i + 2) % 3]))
        a_i, b_i = [i for i in range(3) if i != mid_i]
        adj = (d[mid_i][a_i], d[mid_i][b_i])
        outer = d[a_i][b_i]

        err_adj = max(abs(adj[0] - spacing_px), abs(adj[1] - spacing_px)) \
            / spacing_px
        err_outer = abs(outer - 2.0 * spacing_px) / (2.0 * spacing_px)
        if err_adj > spacing_tol or err_outer > spacing_tol:
            rejected.append((trio, "间距 %.1f/%.1f px（期望 %.1f，偏差 %.1f%%）"
                            % (adj[0], adj[1], spacing_px, err_adj * 100.0)))
            continue

        # 共线：中间圆到两侧连线的距离
        ax, ay = pts[a_i]
        bx, by = pts[b_i]
        mx, my = pts[mid_i]
        base = math.hypot(bx - ax, by - ay)
        if base <= 1e-9:
            rejected.append((trio, "三个圆几乎重合"))
            continue
        off = abs((bx - ax) * (ay - my) - (ax - mx) * (by - ay)) / base
        if off > collinear_tol_px:
            rejected.append((trio, "共线偏差 %.1f px（上限 %.1f）"
                            % (off, collinear_tol_px)))
            continue

        score = err_adj + err_outer + off / spacing_px
        if best is None or score < best[3]:
            best = (trio[a_i], trio[mid_i], trio[b_i], score)
    return best, rejected
