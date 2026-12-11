FROM python:3.13-slim

WORKDIR /opt/proptimus

# Setup OS
RUN useradd --create-home --shell /bin/bash user \
    && chown -R user:user /opt/proptimus

# Install application with its dependencies
COPY pyproject.toml README.md LICENSE /tmp/proptimus_raphan/
COPY src /tmp/proptimus_raphan/src/
RUN pip install --no-cache-dir /tmp/proptimus_raphan \
    && rm -rf /tmp/proptimus_raphan

# Switch to non-root user
USER user

CMD ["raphan", "--help"]
