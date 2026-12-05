# Security Policy

This is a scientific simulation library with no network services, authentication or
stored user data. The Streamlit app runs locally; the only user input it reads is an
optional target image, which is decoded with Pillow, converted to grey scale and
resampled onto the simulation grid. Configuration files are parsed with
`yaml.safe_load`.

If you still find a security problem (for example, unsafe deserialisation of config
or HDF5 files, an image-decoding issue or a vulnerable pinned dependency), please
report it privately through the repository's
[private vulnerability reporting](https://github.com/CommonCapital/Computational-Lithography-Simulator/security/advisories/new) rather than a
public issue. Expect an acknowledgement within a week.

Supported version: the latest release on the default branch.
