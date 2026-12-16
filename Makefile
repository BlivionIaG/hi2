.PHONY: zig test clean
zig:
	cd zig && zig build
	cd zig/tools/quantizer && zig build
test:
	cd zig/tools/quantizer && zig build test --summary all
clean:
	rm -rf zig/zig-out zig/.zig-cache zig/tools/quantizer/zig-out zig/tools/quantizer/.zig-cache
