#! /usr/bin/env sh
set -e

if [ -f ./app/main.py ]; then
    DEFAULT_MODULE_NAME=app.main
elif [ -f ./main.py ]; then
    DEFAULT_MODULE_NAME=main
fi

MODULE_NAME=${MODULE_NAME:-$DEFAULT_MODULE_NAME}
VARIABLE_NAME=${VARIABLE_NAME:-app}
export APP_MODULE=${APP_MODULE:-"$MODULE_NAME:$VARIABLE_NAME"}



HOST=${HOST:-0.0.0.0}
PORT=${PORT:-56015}
LOG_LEVEL=${LOG_LEVEL:-debug}
RELOAD=${RELOAD:-false}
WORKERS=${WORKERS:-1}

# If there's a prestart.sh script in the /app directory or other path specified, run it before starting
PRE_START_PATH=${PRE_START_PATH:-/app/prestart.sh}
echo "Checking for script in $PRE_START_PATH"
if [ -f $PRE_START_PATH ] ; then
    echo "Running script $PRE_START_PATH"
    . "$PRE_START_PATH"
else
    echo "There is no script $PRE_START_PATH"
fi

if [ "$GO_ENV" != "dev" ]; then
    PORT=10000
    LOG_LEVEL=info
fi

export PYTHONIOENCODING=utf-8

# Start Uvicorn
if [ "$RELOAD" = true ] ; then
  export CACHE_JSON_WORKER_COUNT=${CACHE_JSON_WORKER_COUNT:-1}
  echo "uvicorn --reload --host $HOST --port $PORT --log-level $LOG_LEVEL \"$APP_MODULE\""
  exec uvicorn --reload --host $HOST --port $PORT --log-level $LOG_LEVEL "$APP_MODULE"
else
  export CACHE_JSON_WORKER_COUNT=${CACHE_JSON_WORKER_COUNT:-$WORKERS}
  echo "uvicorn --host $HOST --port $PORT --workers $WORKERS --log-level $LOG_LEVEL \"$APP_MODULE\""
  exec uvicorn --host $HOST --port $PORT --workers $WORKERS --log-level $LOG_LEVEL "$APP_MODULE"
fi
