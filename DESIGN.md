# DESIGN.md — Project design system starter

**Unpopulated template.** Replace these prompts with actual project choices before using this file as design guidance. This starter is not a populated or lint-validated design system.

Follow the [DESIGN.md format draft](https://github.com/google-labs-code/design.md/blob/main/docs/spec.md) and the shared VISUAL.md method. Use the brief, approved references, canonical token/component/font/asset sources and representative renders; record approved design, not implementation drift or unaccepted proposals.

When filling the file:

- Replace prompts with concise, project-specific rationale and usage rules. Keep only applicable sections in the order below. Document actual canonical source files or design references; for machine-resolvable local references, wrap an @-prefixed file path (with extension and optional #fragment) in an inline code span, resolved from the DESIGN.md directory.
- Record machine-readable tokens as YAML front matter at the beginning of the file, or fenced YAML within the relevant sections. Include the real project `name`; use `version: alpha` for the current draft if declaring the version, and optional `description`. Define each top-level schema key no more than once. Use names matching canonical owners and quoted brace-wrapped dot-path references to actual existing tokens where useful. Do not put placeholders, guessed values or unsupported schema extensions into parsed YAML.
- Use `omitted` only for intentionally irrelevant token sections, with reasons where helpful; unresolved values are not intentional omissions. Check populated tokens, references, rendered states and the current spec's supported tooling before claiming conformance. Keep this file and canonical source definitions synchronized.

## Overview

Replace with the actual product/brand name, audience, platform, use context and design intent. Explain the desired visual character, what identifies this product, the approved art direction and the boundaries of permissible variation. Cite the approved identity, design artifact or existing visual-system owner.

## Colors

Document the project's real palette, semantic roles, foreground/background relationships, interaction/status usage, and mode differences if applicable. Define `colors` from canonical values as valid CSS colors (include the required `primary` token for this section; quote hex literals). Group theme-dependent tokens where the project uses themes. Explain why the palette fits the identity and which combinations are intended; verify representative contrast pairs.

## Typography

Identify actual font families and usable styles; define the hierarchy and purpose of each role, including responsive or locale-specific changes when applicable. Populate `typography` with role-specific `fontFamily`, `fontSize`, `fontWeight`, `lineHeight` and `letterSpacing`; include `fontFeature` or `fontVariation` only where used. Document the font source, fallback strategy, numeric treatment and approved usage.

## Layout

Describe the actual grid or layout model, content widths, gutters, spacing relationships, density, safe areas and breakpoint behavior. Derive `spacing` from the canonical spacing/layout definitions using dimensions or unitless numbers; group responsive values only when appropriate. Keep breakpoint ranges, reflow behavior and layout decisions in prose and link the actual implementation owner.

## Elevation & Depth

Explain the project's actual surface hierarchy, tonal separation, borders, layering and shadows where used. Document placement and the relevant source definitions; distinguish when elevation conveys a real affordance from decorative treatment. This section is prose; do not invent an elevation token group.

## Shapes

Specify the project's geometric language and which shapes, corners and component contours are used. Populate `rounded` with the actual named radius dimensions. Explain usage, exceptions and nested geometry based on the canonical system.

## Motion & Micro-interaction

Describe which interactions or narrative moments move, their purpose, choreography, and reduced-motion behavior. If motion tokens exist, populate `motion` with purpose-named entries using `duration`, `delay` (milliseconds with `ms`) and `timingFunction`. Link canonical motion definitions and note context-specific variations.

## Voice & Content Strategy

Document the project's actual tone, capitalization, terminology, action-label grammar, state/recovery messages, and number/date/unit conventions. Use verified product terminology and approved examples. This section is prose; do not invent a content-token group.

## Components

Identify the canonical component library or source files and the relevant component families for this product. Document anatomy, permitted variants, geometry, typography, interaction/accessibility states and contextual usage. Populate `components` for actual component or state variants using the spec's properties (`backgroundColor`, `textColor`, `typography`, `rounded`, `padding`, `size`, `height`, `width`) with literals or references to defined tokens. Point to existing implementations or design artifacts for behavior and properties beyond this schema.

## Do's and Don'ts

Replace with the handful of specific decisions and pitfalls that preserve this project's approved identity and experience. Explain concrete boundaries, exceptions and rationale; use project examples rather than generic design advice.
