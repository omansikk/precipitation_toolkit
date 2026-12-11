"""Independent manufactured two-coefficient model. Standard library only."""
from dataclasses import dataclass

VERSION = "linear-size-example/1"
CAPABILITIES = {"D43": ("um", "volume")}
COORDINATES = {
    "a": {"meaning": "Intercept in um", "transform": "identity", "bounds": [2., 12.], "scale": 2.},
    "b": {"meaning": "Slope in um per hour", "transform": "identity", "bounds": [-.5, 2.], "scale": .5},
}
PROVENANCE = dict(version=VERSION, deterministic=True, parallel_safe=True, batch_safe=True,
                  runtime="O(number of requested records), serial calls in the example",
                  sharing="a and b shared within the explicitly declared panel",
                  uncertainty="deterministic latent value; covariance specified separately",
                  domain="synthetic hypothetical clocks from 0 to 4 h, pre_sample/post_sample")


@dataclass(frozen=True)
class Reading:
    key: tuple
    channel: str
    value: float
    unit: str
    basis: str


def predict(parameters, experiment, requests):
    if set(parameters) != set(COORDINATES) or any(
        not spec["bounds"][0] <= parameters[name] <= spec["bounds"][1]
        for name, spec in COORDINATES.items()
    ):
        raise ValueError("Coordinates outside the declared domain")

    if experiment["run"]["regime"] != "synthetic_linear":
        raise ValueError("Unsupported experiment regime")

    for key, channel in requests:
        h = float.fromhex(key[2]) / 3600
        if key[3] not in {"pre_sample", "post_sample"} or not 0 <= h <= 4 or channel != "D43":
            raise ValueError("Unsupported phase, time or channel")

        yield Reading(key, channel, parameters["a"] + parameters["b"]*h, *CAPABILITIES[channel])
