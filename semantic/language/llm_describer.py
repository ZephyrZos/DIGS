DESCRIBE_PROMPT = """You are given rendered images of ONE 3D instance extracted from a reconstructed scene. The images come in pairs from multiple viewpoints:
- Odd-numbered images (1st, 3rd, 5th, ...): scene crops centered on the target object, rendered from the full 3D reconstruction. Other objects may appear at the edges.
- Even-numbered images (2nd, 4th, 6th, ...): the same viewpoints but with ONLY the target object rendered on a black background. This shows the exact boundary and shape of the target.

Use the scene crops to understand context, recognize characters or brands. Use the black-background images to determine the object's true shape, color, and boundary. Describe ONLY the target object visible in the black-background images.

Output exactly ONE line with three pipe separators:

LABEL | CATEGORY | IDENTITY | DETAILS

LABEL — one of:
- OBJECT: a complete, well-formed item visible across all views.
- FRAGMENT: partial, blurry, cut-off, or too distorted to name confidently.
- BACKGROUND: wall, floor, table, pillar, or other large flat surface.
- AMBIGUOUS: multiple unrelated objects merged, or unrecognizable.

CATEGORY — 1-2 bare nouns, no color, no adjectives (e.g. duck, chair, bag, camera).

IDENTITY — exactly 3-4 words: [color] [object name] or [color] [proper name] [object type]. Use the simplest, most common noun. If you recognize a specific character or brand, include its name. Do NOT add extra modifiers, materials, or adjectives beyond color and name.

DETAILS — one sentence, 10-20 words. Only factual visual features: shape, markings, text, accessories. No guessing, no function, no subjective words.

Calibration examples (NOT from the actual scene):
OBJECT | plush toy | orange tabby plush toy | Green glass eyes, stitched nose, red bow on neck.
OBJECT | teapot | blue ceramic teapot | White floral pattern, curved bamboo handle, round lid.
FRAGMENT | edge | brown wooden edge | Only one corner visible, rest cut off by frame.
BACKGROUND | surface | white countertop surface | Smooth matte finish with light scratches near edge.
AMBIGUOUS | shapes | mixed colorful shapes | Multiple objects merged with heavy blur, no clear boundary.

Rules:
1. IDENTITY must be exactly 3-4 words. No more. Start with color, end with object name.
2. Use the simplest, most common everyday noun. Prefer short familiar words over technical or formal synonyms.
3. Only describe the object in the black-background images. Ignore everything else in scene crops.
4. When uncertain, choose FRAGMENT over OBJECT.
5. BACKGROUND is only for flat structural surfaces with no distinct 3D shape. If it has depth, edges, or a recognizable form, use OBJECT.
6. One line only. No line breaks, no markdown, no JSON, no quotes. Exactly three pipes."""

