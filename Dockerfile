# Replication image for "Globally Optimal Data-Association-Free Landmark-Based
# Localization Using Semidefinite Relaxations" (Korotkine, Cohen, Forbes, RA-L 2025).
#
# CPU-only. MOSEK (commercial) is NOT used: the `mosek` pip package is installed only
# so that the vendored certifiable-tools can be imported; no license is present and
# every SDP is routed to an open solver (CVXPY + Clarabel, SCS fallback) by
# docker/open_sdp.py (monkey patch, no upstream file is edited).
#
# Build:
#   docker build --progress=plain -t osrr/decargroup__certifiable_uda_loc:demo .
# Run the demo (unit tests + small simulated Monte-Carlo + Lost-in-the-Woods window):
#   docker run --rm --name osrr_cert_uda osrr/decargroup__certifiable_uda_loc:demo
# Options (env): DEMO_SOLVER=clarabel|scs, DEMO_TRIALS=<n per config>, SKIP_TESTS=1
FROM python:3.9-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      git build-essential libsuitesparse-dev ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /ws
COPY requirements.txt /ws/requirements.txt
# chompack 2.3.3 has no cp39 wheel -> 2.3.4 (certifiable-tools uses py3.9 syntax, so 3.8 is not usable)
RUN sed -i 's/^chompack==2.3.3/chompack==2.3.4/' /ws/requirements.txt \
 && pip install --upgrade "pip<25" \
 && pip install -r /ws/requirements.txt \
 && pip install "git+https://github.com/decargroup/pymlg@main" evo coloredlogs

COPY . /ws/certifiable_uda_loc
WORKDIR /ws/certifiable_uda_loc

# Submodules (empty in the checkout): fetch at the commits pinned by the superproject.
# constraint_learning's .gitmodules uses an SSH URL; use HTTPS instead.
# certifiable-tools: the pinned 434d7cf lacks info["dual_cost"] required by run_monte_carlo.py
# (KeyError); use the head of the qol-additions branch (2eec9d1, .gitmodules says "qol_additions").
# navlie: the pinned effb2fe lacks plot_poses(kwargs_line=...) used by run_monte_carlo.py;
# use 3a82c3b ("Plot poses modifications", Apr 2025, later merged upstream as PR #132).
RUN set -e; for spec in \
      navlie=https://github.com/decargroup/navlie.git@3a82c3b \
      constraint_learning=https://github.com/vkorotkine/constraint_learning.git@415219fa3ecfd021e48169f3ec848a26b68306e5 \
      aer1513=https://github.com/utiasASRL/aer1513.git@0eaadc59cc5d04370987cddaa6ad076f35701887 \
      pyfactorgraph=https://github.com/vkorotkine/pyfactorgraph.git@86ad37c2d5f7c80cfce091bb38ca608d89667b0c \
      pylgmath=https://github.com/vkorotkine/pylgmath.git@1778b12d48b005ad6fe1da61e557c414a63f23b5 \
      certifiable-tools=https://github.com/vkorotkine/certifiable-tools.git@2eec9d1 ; do \
      d=${spec%%=*}; rest=${spec#*=}; url=${rest%@*}; sha=${rest##*@}; \
      rm -rf $d; git clone -q $url $d; git -C $d checkout -q $sha; done \
 && for d in navlie pyfactorgraph pylgmath constraint_learning certifiable-tools poly_matrix certifiable_uda_loc; do \
      pip install --no-deps -e ./$d; done

# Hard-coded author path -> container path (image copy only).
RUN sed -i 's|^project_root_dir = .*|project_root_dir = "/ws/certifiable_uda_loc/"|' \
      certifiable_uda_loc/certifiable_uda_loc/path_configuration.py

# Open-solver hook: a .pth file patches cert_tools.sdp_solvers.solve_sdp_mosek right after
# it is imported (in every interpreter, incl. joblib workers) when OSRR_OPEN_SDP=1.
RUN SP=$(python -c 'import site; print(site.getsitepackages()[0])') \
 && cp docker/open_sdp.py docker/osrr_open_sdp.pth "$SP"/
ENV OSRR_OPEN_SDP=1

CMD ["bash", "docker/run_demo.sh"]
