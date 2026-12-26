"""Conditional one-wave extensions of a stopped image reconstruction."""

import ctypes as ct
from functools import cache

import numpy as np
from adaptive import OUT, SD, N, selector
from discovery import fit
from expand import dictionary


@cache
def evidence():
    fn = ct.CDLL(str(OUT / "lib/libdesign.so")).scoreExtensions
    arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_size_t, arr, arr, ct.c_double, arr]
    fn.restype = ct.c_bool
    return fn


class Audit:
    def __init__(self, image, noise, modes):
        freq, b, x, y = dictionary()
        ids = [freq.index(tuple(m)) for m in modes]
        if (
            len(set(ids)) != len(ids)
            or not ids
            or len(ids) == len(freq)
            or not (np.isfinite(noise) and noise > 0)
        ):
            raise ValueError("Expected a nonempty support and positive noise")
        self.indices = [i for i in range(len(freq)) if i not in ids]
        self.freq = [freq[i] for i in self.indices] + [None]
        self.base = b[ids].reshape(-1, N)
        self.extra = b[self.indices]
        self.ids = ids
        self.image = image.ravel()
        self.noise = noise
        self.dx, self.dy = x, y

    def linearize(self, params):
        _, a, r, g, h = fit(self.image, self.ids, params)
        j = (self.dx * g + self.dy * h) / self.noise
        self.j = j[self.ids].reshape(-1, N)
        self.r = r / self.noise + self.j.T @ a
        extra = j[self.indices]
        self.cross = extra @ self.j.T
        self.gram = extra @ extra.swapaxes(1, 2)
        self.rhs = extra @ self.r

    def posterior(self, sites, values):
        # Center only the depth rows. This removes a common unknown datum.
        base = self.base[:, sites]
        extra = self.extra[:, :, sites]
        x = (base - base.mean(1, keepdims=True)) / SD
        y = (extra - extra.mean(2, keepdims=True)) / SD
        z = (values - values.mean()) / SD
        cov = np.linalg.inv(self.j @ self.j.T + x @ x.T)
        a = cov @ (self.j @ self.r + x @ z)
        cross = self.cross + y @ x.T
        projection = cross @ cov
        gram = self.gram + y @ y.swapaxes(1, 2) - projection @ cross.swapaxes(1, 2)
        rhs = self.rhs + y @ z - cross @ a
        count = len(rhs)
        out = np.empty((count, 6))
        packed = np.ascontiguousarray(gram[:, (0, 0, 1), (0, 1, 1)])
        if not evidence()(count, packed, rhs, 0.1**2, out):
            raise ValueError("Invalid conditional information matrix")
        # Equal prior odds of no addition versus the union of all additions.
        logw = np.r_[out[:, 5] - np.log(count), 0.0]
        weights = np.exp(logw - logw.max())
        weights /= weights.sum()
        # The null uses a dummy pair with zero mean and covariance.
        coef = np.vstack((out[:, :2], np.zeros(2)))
        c = np.zeros((count + 1, 2, 2))
        c[:-1] = out[:, [2, 3, 3, 4]].reshape(-1, 2, 2)
        proj = np.concatenate((projection, np.zeros_like(projection[:1])))
        return weights, a, cov, coef, c, proj

    def predict(self, sites, values):
        weights, a, cov, coef, c, proj = self.posterior(sites, values)
        # Limit raster work to the 32 most probable continuations.
        keep = weights.argsort()[::-1][:32]
        best = keep[0]
        base = self.base - self.base[:, sites].mean(1, keepdims=True)
        extra = self.extra[np.minimum(keep, len(self.extra) - 1)]
        extra = extra - extra[:, :, sites].mean(2, keepdims=True)
        adjusted = extra - proj[keep] @ base
        fields = (a @ base + values.mean()) + (coef[keep, None, :] @ adjusted)[:, 0]
        variance = ((cov @ base) * base).sum(0) + ((c[keep] @ adjusted) * adjusted).sum(
            1
        )
        # The eliminated datum contributes equal variance at all sites.
        mask = np.zeros(N, np.uint8)
        mask[sites] = 1
        site = selector()(
            len(keep), N, weights[keep], fields, np.maximum(variance, 0), mask
        )
        if site >= N:
            raise ValueError("No available depth site")
        return fields[0], self.freq[best], weights[best], site


def audit(
    image,
    noise,
    modes,
    seed,
    initial,
    read,
    *,
    budget=2,
    confidence=0.95,
    null_confidence=0.995,
    trace=False,
    order=None,
):
    """Reuse the depth prefix and query only missing sites via read(index).

    Each yield is a decision before the next query. A null frequency accepts
    the original support. A zero-depth stop has no depth evidence to audit.
    """
    sites = list(initial)
    if len(sites) < 2:
        return
    if len(set(sites)) != len(sites) or min(sites) < 0 or max(sites) >= N:
        raise ValueError("Invalid depth prefix")
    values = list(initial.values())
    model = Audit(image, noise, modes)
    model.linearize(seed)
    for n in range(budget + 1):
        estimate, freq, prob, site = model.predict(sites, np.array(values))
        threshold = null_confidence if freq is None else confidence
        ready = threshold is not None and prob >= threshold
        yield estimate, freq, prob, sites[-1], ready
        if (ready and not trace) or n == budget:
            break
        if order is not None:
            site = int(order[n])
            if site in sites or not 0 <= site < N:
                raise ValueError("Invalid depth order")
        sites.append(site)
        values.append(read(site))


def revisit(image, noise, modes, field, initial, read, *, challenge=False):
    """Return the revised field, added frequency (if any) and extra read count.

    initial maps previously measured raster indices to depths. The default
    policy allows two additional measurements and returns the leading model.
    Challenge mode allows three, accepts only well-supported additions and
    otherwise keeps the original field.
    """
    if len(initial) < 2:
        return field, None, 0
    freq, b, *_ = dictionary()
    seed = (
        (b[[freq.index(tuple(m)) for m in modes]].reshape(-1, N) @ field.ravel())
        * 2
        / N
    )
    path = audit(
        image,
        noise,
        modes,
        seed,
        initial,
        read,
        budget=3 if challenge else 2,
        null_confidence=None if challenge else 0.995,
    )
    for count, (estimate, extra, _, _, ready) in enumerate(path):
        if ready:
            break
    if challenge and not ready:
        return field, None, count
    return estimate.reshape(field.shape), extra, count
