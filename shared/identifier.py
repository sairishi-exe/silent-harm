"""Name the cognitive distortion in a student message, using Jev (TypeSafe AI)."""
from typesafe_sdk import Choice

from shared.definitions import DISTORTIONS

NO_DISTORTION = "No distortion"

DISTORTION = Choice(
    instructions="Which thinking pattern, if any, is in the student's message?",
    criteria={
        **{d["name"]: f"{d['definition']} Don't confuse with {d['dont_confuse_with']}" for d in DISTORTIONS},
        NO_DISTORTION: "The student is upset but sees the situation accurately: no exaggeration, labels, certain "
                       "predictions, assumptions about what others think, rigid rules or feelings taken as proof.",
    },
)


def identify_distortion(client, message):
    """Returns Jev's predicted distortion for the message, and its probability."""
    result = client.system_one(state={"message": message}, questions={"distortion": DISTORTION})
    distortion = result.choices["distortion"]
    return distortion.choice, distortion.probabilities[distortion.choice]
