"""Application owner. The test equipment and its parameters are not imported here."""

from dataclasses import dataclass

import plant
import torch

import ipom


@dataclass(frozen=True)
class Choice:
    controls: torch.Tensor
    forecasts: torch.Tensor
    scores: torch.Tensor
    index: torch.Tensor


def compare(view, position, target, options, tag):
    """Simulate whole sequences. Only independent batch lanes may choose separately."""
    if position.ndim != 2 or position.size(1) != 2 or position.shape != target.shape:
        raise ValueError("expected two coordinates per lane")
    if options.shape != (6, len(position), 3):
        raise ValueError("expected six sets of three commands")
    for x in (position, target, options):
        if x.dtype != plant.DTYPE or x.device.type != "cpu" or not bool(torch.isfinite(x).all()):
            raise ValueError("expected finite CPU doubles")
    # Supply a tentative frame on this disposable draft. The owner discards it.
    anchor = torch.cat((position, options[0]), dim=-1)
    slots = plant.LIVE_INPUT
    plant.controls(view, slots, anchor, tag + "-proposal-")
    proposals = []
    for i, commands in enumerate(options):
        alternative = dict(zip(slots[1:], commands.split(1, dim=1), strict=True))
        branch = view.imagine_program(
            f"course{i}", plant.OWNER, slots[0], slots[1:], plant.LIVE_OUTPUT, **alternative
        )
        try:
            if branch.explain("result").origin != "imagined":
                raise RuntimeError("wrong proposal origin")
            proposals.append(branch.read("result"))
        finally:
            branch.cancel()
    if not set(plant.LIVE_OUTPUT).isdisjoint(view.addresses()):
        raise RuntimeError("a branch changed the parent")
    forecasts = torch.stack(proposals)
    score = (forecasts - target[None]).square().mean(-1)
    if not bool(score.isfinite().all()):
        raise ArithmeticError("unrepresentable distances")
    index = score.argmin(0)
    return Choice(options[index, torch.arange(len(position))], forecasts, score, index)


class Controller:
    """Local single-writer example. The caller retains the accepted stamp and image."""

    def __init__(self, book, stamp, digest, batch, trace=None):
        self.book = book
        self.stamp = stamp
        self.digest = digest
        self.batch = batch
        self.drivers = [plant.driver(trace)]

    def draft(self):
        return self.book.edit(self.stamp, image=self.digest, drivers=self.drivers)

    def _admit(self, candidate, key, *, program=False):
        review = plant.review_order if program else plant.review
        checks = candidate.check(plant.source(), lambda view: review(view, self.batch))
        if not all(checks.values()):
            raise RuntimeError("candidate assessment failed")
        self.stamp = candidate.publish(key).stamp

    def deploy(self, image):
        if image.digest != self.digest:
            raise ipom.Conflict("the supplied image does not match the accepted digest")
        self._admit(self.book.stage(self.stamp, image, self.drivers, batch=self.batch), "start")

    def _issue(self, draft, request, address, delay):
        ack = draft.commit(request, release=address, feedback_delay=delay)
        self.stamp = ack.stamp
        if ack.response is None:
            raise ipom.Conflict("the previous response cannot be replayed")
        return ipom.decode(ack.response)["value"]

    def ask_stations(self, phase, samples, *, lots=None):
        """An issue is not a label. The host may exit before supplying any outcomes."""
        forecasts = {}
        if lots is not None:
            d = self.draft()
            d.observe("lot", lots, source="lots")
            d.run(plant.LOOKUP)
            forecasts["codes"] = self._issue(d, "codes", "correction", 8 * len(samples))
        for name, points in samples.items():
            if name not in plant.STATIONS or points.shape != (self.batch, 8, 3):
                raise ValueError("each selected station needs eight observations")
            for j, row in enumerate(points.unbind(1)):
                tag = f"{phase}{name}{j}"
                d = self.draft()
                d.observe("start", row[:, :2], source=tag + "x")
                d.observe("s0", row[:, 2:], source=tag + "u")
                d.run(plant.station(name))
                forecasts[tag] = self._issue(d, tag, "mid1", 7 - j)
        return forecasts

    def _receive(self, measurements, key):
        d = self.draft()
        for request, value in reversed(measurements):
            ack = self.book.lookup(request)
            if ack is None:
                raise ipom.Conflict("no such prediction")
            d.feedback(ack.stamp, value, source="label-" + request)
        self.stamp = d.commit(key).stamp

    def _fit(self, name, method, tag):
        candidate = self.book.acquire(
            self.stamp, image=self.digest, drivers=self.drivers, region=name, learner=method
        )
        self._admit(candidate, tag, program=name == plant.OWNER)

    def fit_stations(self, phase, outcomes, *, corrections=None):
        measurements = [] if corrections is None else [("codes", corrections)]
        names = [] if corrections is None else ["offset"]
        for name, labels in outcomes.items():
            if name not in plant.STATIONS or labels.shape != (self.batch, 8, 2):
                raise ValueError("expected eight measurements for a station")
            names.append(name)
            measurements.extend((f"{phase}{name}{i}", y) for i, y in enumerate(labels.unbind(1)))
        self._receive(measurements, phase + "observations")
        for name in names:
            self._fit(name, plant.learner(name), phase + "fit" + name)

    def open_meter(self, keys, control):
        d = self.draft()
        d.observe("lot", keys, source="lookup")
        d.observe("reserve", control[:, :2], source="holdX")
        d.observe("load", control[:, 2:], source="holdU")
        d.run(plant.LOOKUP, plant.SPARE)
        d.run(plant.COUNT)
        d.run(plant.COUNT)
        self.stamp = d.commit("independent").stamp

    def ask_order(self, phase, examples):
        forecasts = {}
        for j, sample in enumerate(examples):
            d = self.draft()
            tag = f"{phase}path{j}"
            plant.controls(d, plant.TRAIN_INPUT, sample, tag)
            d.run(plant.PROBE)
            forecasts[tag] = self._issue(d, tag, "guess", 1 - j)
        return forecasts

    def fit_order(self, phase, outcomes, *, limit=0.0025, margin=0.00001):
        self._receive([(f"{phase}path{i}", y) for i, y in enumerate(outcomes)], phase + "terminal")
        self._fit("path", plant.study(limit, margin), phase + "program")
        d = self.draft()
        try:
            return d.program("path")
        finally:
            d.cancel()

    def forecast_stations(self, probes):
        """Dry runs for comparison with independent instrument readings."""
        predicted = {}
        for name, points in probes.items():
            if name not in plant.STATIONS or points.shape != (self.batch, 4, 3):
                raise ValueError("expected four separate probes per station")
            d = self.draft()
            try:
                out = []
                for i, row in enumerate(points.unbind(1)):
                    d.observe("start", row[:, :2], source=f"probe-x{i}")
                    d.observe("s0", row[:, 2:], source=f"probe-u{i}")
                    d.run(plant.station(name))
                    out.append(d.read("mid1"))
                predicted[name] = torch.stack(out, dim=1)
            finally:
                d.cancel()
        return predicted

    def inspect_shift(self, forecasts, outcomes):
        if forecasts.keys() != outcomes.keys() or set(outcomes) != set(plant.STATIONS):
            raise ValueError("measure both stations")
        errors = {}
        for name, y in outcomes.items():
            if forecasts[name].shape != y.shape or y.shape != (self.batch, 4, 2):
                raise ValueError("unexpected probe layout")
            loss = (forecasts[name] - y).square().mean()
            if not bool(loss.isfinite()):
                raise ValueError("invalid diagnosis")
            errors[name] = float(loss)
        suspects = tuple(k for k in plant.STATIONS if errors[k] > 0.005)
        if not suspects:
            return errors, None
        return errors, self.book.plan_reset(self.stamp, image=self.digest, regions=suspects)

    def approve_shift(self, plan, reason):
        if plan.base != self.stamp or plan.image != self.digest:
            raise ipom.Conflict("review is stale")
        self._admit(self.book.reset(plan, drivers=self.drivers, reason=reason), "reset")

    def propose(self, tag, position, target, options):
        d = self.draft()
        try:
            return compare(d, position, target, options, tag)
        finally:
            d.cancel()

    def begin(self, tag, position, authorized):
        """Bind the actual approved input and execute the first step again."""
        d = self.draft()
        frame = torch.cat((position, authorized), dim=1)
        slots = plant.LIVE_INPUT
        plant.controls(d, slots, frame, tag + "-live-")
        d.begin_program(plant.OWNER, slots[0], slots[1:], plant.LIVE_OUTPUT)
        d.advance_program()
        first = d.read("next1")
        self.stamp = d.commit(tag + "-pause").stamp
        return first

    def finish(self, tag):
        paused = self.book.lookup(tag + "-pause")
        if paused is None or paused.stamp != self.stamp:
            raise ipom.Conflict("no matching saved job at the current position")
        d = self.draft()
        if d.execution is None or d.execution.remaining != 2:
            raise ipom.Conflict("wrong execution position")
        d.advance_program()
        d.advance_program()
        lineage = d.explain("result")
        ack = d.commit(tag + "-finish", release="result")
        self.stamp = ack.stamp
        if ack.response is None:
            raise ipom.Conflict("result already issued")
        return ipom.decode(ack.response)["value"], lineage
