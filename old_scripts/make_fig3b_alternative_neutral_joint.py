"""Render the neutral Lian+Imig surrogate Fig. 3b diagnostic."""

from __future__ import annotations

import make_fig3b_alternative_baryonic_envelope as figure


def main():
    figure.PREFIX = "fig3b_neutral_joint"
    figure.OUT_NAME = "fig3b_alternative_neutral_joint_diagnostic.png"
    figure.BARYON_SPEED_COLUMN = "Newtonian_neutral_joint"
    figure.SYSTEMATIC_PATH = figure.OUT / "fig3b_baryonic_envelope_p50_radial.csv"
    figure.SYSTEMATIC_SPEED_COLUMN = "Newtonian_mcgaugh_imig"
    figure.main()


if __name__ == "__main__":
    main()
