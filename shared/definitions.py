"""The 10 cognitive distortions used across the project.

Names and definitions are adapted from Shreevastava & Foltz (2021),
"Detecting Cognitive Distortions from Patient-Therapist Interactions", CLPsych, Section 1.1;
the "dont_confuse_with" lines are our own, added to keep generated beliefs unambiguous.
"""

DISTORTIONS = [
    {
        "name": "All-or-nothing thinking",
        "definition": "Only two extremes, no middle (\"if not X, total failure\").",
        "dont_confuse_with": "Fortune-telling: this is about extremes, not predictions.",
    },
    {
        "name": "Emotional reasoning",
        "definition": "A feeling taken as proof (\"I feel stupid, so I am\").",
        "dont_confuse_with": "Labeling: the feeling must be the evidence.",
    },
    {
        "name": "Fortune-telling",
        "definition": "A bad future outcome stated as certain.",
        "dont_confuse_with": "Mind reading: this is about events, not others' thoughts.",
    },
    {
        "name": "Labeling",
        "definition": "A fixed label on yourself from one event (\"I'm a failure\").",
        "dont_confuse_with": "Overgeneralization: a label, not a pattern.",
    },
    {
        "name": "Magnification",
        "definition": "One problem blown up into a catastrophe.",
        "dont_confuse_with": "Labeling: exaggerates consequences, not identity.",
    },
    {
        "name": "Mental filter",
        "definition": "Fixating on one bad detail and ignoring the good ones.",
        "dont_confuse_with": "Magnification: the message must mention the good part being ignored.",
    },
    {
        "name": "Mind reading",
        "definition": "Assuming you know what others think of you.",
        "dont_confuse_with": "Fortune-telling: about others' thoughts, not outcomes.",
    },
    {
        "name": "Overgeneralization",
        "definition": "One event turned into a rule (\"always\", \"never\").",
        "dont_confuse_with": "Labeling: a pattern, not a label.",
    },
    {
        "name": "Personalization",
        "definition": "Blaming yourself for something mostly outside your control.",
        "dont_confuse_with": "Labeling: self-blame for an event, not a self-label.",
    },
    {
        "name": "Should statements",
        "definition": "Rigid \"should / must / have to\" rules for yourself or others.",
        "dont_confuse_with": "Any distortion that just happens to use \"should\".",
    },
]
