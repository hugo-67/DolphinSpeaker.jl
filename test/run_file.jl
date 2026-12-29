# Used by runtests.jl: run one test file and write "passed failed skipped" to a result file.
#   julia --project=. test/run_file.jl RESULT RUN_FILE_TEST
using Test

function run_file_counts(set)
    passed, failed, skipped = set.n_passed, 0, 0
    for r in set.results
        if r isa Test.DefaultTestSet
            p, f, s = run_file_counts(r)
            passed += p; failed += f; skipped += s
        elseif r isa Test.Fail || r isa Test.Error
            failed += 1
        elseif r isa Test.Broken
            skipped += 1
        end
    end
    passed, failed, skipped
end

const RUN_FILE_RESULT = popfirst!(ARGS)
const RUN_FILE_TEST = abspath(popfirst!(ARGS))
const RUN_FILE_SET = Test.DefaultTestSet(basename(RUN_FILE_TEST))
Test.push_testset(RUN_FILE_SET)
try
    include(RUN_FILE_TEST)
catch err
    showerror(stdout, err, catch_backtrace())
    println()
    Test.record(RUN_FILE_SET, Test.Error(:nontest_error, Expr(:tuple), err, Base.current_exceptions(), LineNumberNode(0, Symbol(RUN_FILE_TEST))))
finally
    Test.pop_testset()
end
let (passed, failed, skipped) = run_file_counts(RUN_FILE_SET)
    write(RUN_FILE_RESULT, "$passed $failed $skipped")
    exit(failed == 0 ? 0 : 1)
end
