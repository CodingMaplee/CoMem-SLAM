"""Nonlearned joint-consensus ranking of original LGR local hypotheses."""

import numpy as np

from comem.runtime.joint_correspondence_evidence import _unique


def rank_local_hypotheses(current, histories, local, *, history_mass=1., acceptance_radius=1.6):
    usable = [(g, _unique(g)) for g in histories]
    usable = [(g, e) for g, e in usable if e is not None and len(e[0]) >= 3]
    if not usable: return []
    chunks = []; c = _unique(current)
    if c is not None: chunks.append(c)
    chunks.extend((x, y, w*history_mass/len(usable)) for _, (x, y, w) in usable)
    x, y, w = [np.concatenate([c[k] for c in chunks]) for k in range(3)]
    pool = []
    for slot, item in enumerate(local):
        for index, (t, votes) in enumerate(zip(item['poses'], item['votes'])):
            residual = np.linalg.norm(x@t[:3, :3].T+t[:3, 3]-y, axis=1)
            score = float(np.sum(w*np.maximum(1-(residual/acceptance_radius)**2, 0)**2))
            pool.append({'id': f'retained-joint-local-h{slot}-p{index}', 'estimated': np.asarray(t),
                         'consensus': score, 'native_votes': int(votes), 'slot': slot, 'index': index})
    return sorted(pool, key=lambda p: (-p['consensus'], -p['native_votes'], p['slot'], p['index']))


def select_ranked_hypotheses(pool, existing, budget, *, diverse=False, translation_m=1., rotation_deg=5.):
    if budget < 0: raise ValueError('Negative extra-pose budget')
    selected = []; occupied = [np.asarray(t) for t in existing]
    for item in pool:
        if len(selected) == budget: break
        t = item['estimated']
        if diverse:
            nearby = False
            for previous in occupied:
                distance = np.linalg.norm(t[:3, 3]-previous[:3, 3])
                angle = np.degrees(np.arccos(np.clip((np.trace(t[:3, :3]@previous[:3, :3].T)-1)/2, -1, 1)))
                if distance < translation_m and angle < rotation_deg:
                    nearby = True; break
            if nearby: continue
        selected.append((item['id'], t)); occupied.append(t)
    return selected
