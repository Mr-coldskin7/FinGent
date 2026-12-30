FROM node:24-alpine AS build
WORKDIR /build
COPY Frontend/package.json Frontend/package-lock.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund
COPY Frontend/ ./
# Use the page origin even on LAN clients and non-default host ports.
RUN VITE_API_BASE_URL=. npm run build && npm run build:site \
    && test -s dist/index.html \
    && test -s dist/site/index.html \
    && test -s dist/replay/index.html

FROM nginx:1.27-alpine AS web
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /build/dist /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 CMD ["wget", "-q", "-O", "/dev/null", "http://127.0.0.1:80/"]
