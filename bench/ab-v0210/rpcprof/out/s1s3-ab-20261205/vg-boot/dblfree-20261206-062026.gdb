set pagination off
set confirm off
handle SIGPIPE nostop noprint pass
catch signal SIGABRT SIGSEGV
commands
  silent
  echo \n===== TRAPPED at startup =====\n
  echo ----- faulting thread -----\n
  bt full
  info args
  info locals
  info registers
  echo \n----- all threads -----\n
  thread apply all bt
  echo \n===== END TRACE =====\n
  detach
  quit
end
run
continue
